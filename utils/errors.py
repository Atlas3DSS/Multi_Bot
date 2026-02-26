"""
Error handling and recovery utilities.

Provides circuit breakers, retry logic, and graceful degradation
for API failures.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from typing import Any, Callable, TypeVar, ParamSpec

logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered


@dataclass
class CircuitBreaker:
    """
    Circuit breaker pattern implementation for API calls.

    Prevents cascading failures by temporarily disabling calls
    to failing services.
    """

    name: str
    failure_threshold: int = 5
    recovery_timeout: float = 60.0
    half_open_max_calls: int = 3

    # State
    state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    failure_count: int = field(default=0, init=False)
    success_count: int = field(default=0, init=False)
    last_failure_time: float = field(default=0.0, init=False)
    half_open_calls: int = field(default=0, init=False)

    def __post_init__(self):
        self._lock = asyncio.Lock()

    async def can_execute(self) -> bool:
        """Check if the circuit allows execution."""
        async with self._lock:
            if self.state == CircuitState.CLOSED:
                return True

            if self.state == CircuitState.OPEN:
                if time.monotonic() - self.last_failure_time >= self.recovery_timeout:
                    logger.info(
                        "Circuit %s transitioning to HALF_OPEN after timeout",
                        self.name
                    )
                    self.state = CircuitState.HALF_OPEN
                    self.half_open_calls = 0
                    return True
                return False

            # HALF_OPEN state
            if self.half_open_calls < self.half_open_max_calls:
                self.half_open_calls += 1
                return True
            return False

    async def record_success(self) -> None:
        """Record a successful call."""
        async with self._lock:
            self.failure_count = 0
            self.success_count += 1

            if self.state == CircuitState.HALF_OPEN:
                if self.success_count >= self.half_open_max_calls:
                    logger.info("Circuit %s recovered, transitioning to CLOSED", self.name)
                    self.state = CircuitState.CLOSED
                    self.success_count = 0

    async def record_failure(self, error: Exception | None = None) -> None:
        """Record a failed call."""
        async with self._lock:
            self.failure_count += 1
            self.last_failure_time = time.monotonic()
            self.success_count = 0

            if self.state == CircuitState.HALF_OPEN:
                logger.warning(
                    "Circuit %s failed during HALF_OPEN, transitioning to OPEN: %s",
                    self.name,
                    error
                )
                self.state = CircuitState.OPEN

            elif self.failure_count >= self.failure_threshold:
                logger.warning(
                    "Circuit %s tripped after %d failures, transitioning to OPEN: %s",
                    self.name,
                    self.failure_count,
                    error
                )
                self.state = CircuitState.OPEN

    def reset(self) -> None:
        """Manually reset the circuit breaker."""
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.half_open_calls = 0
        logger.info("Circuit %s manually reset to CLOSED", self.name)


class CircuitOpenError(Exception):
    """Raised when a circuit breaker is open."""

    def __init__(self, circuit_name: str, recovery_seconds: float):
        self.circuit_name = circuit_name
        self.recovery_seconds = recovery_seconds
        super().__init__(
            f"Circuit '{circuit_name}' is open. "
            f"Service may recover in {recovery_seconds:.1f}s."
        )


# Global circuit breaker registry
_circuit_breakers: dict[str, CircuitBreaker] = {}


def get_circuit_breaker(
    name: str,
    failure_threshold: int = 5,
    recovery_timeout: float = 60.0,
) -> CircuitBreaker:
    """Get or create a circuit breaker by name."""
    if name not in _circuit_breakers:
        _circuit_breakers[name] = CircuitBreaker(
            name=name,
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )
    return _circuit_breakers[name]


def with_circuit_breaker(
    circuit_name: str,
    failure_threshold: int = 5,
    recovery_timeout: float = 60.0,
    fallback: Callable[..., T] | None = None,
):
    """
    Decorator to wrap async functions with circuit breaker protection.

    Args:
        circuit_name: Name of the circuit breaker
        failure_threshold: Number of failures before opening
        recovery_timeout: Seconds to wait before testing recovery
        fallback: Optional fallback function to call when circuit is open
    """
    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        @wraps(func)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            circuit = get_circuit_breaker(circuit_name, failure_threshold, recovery_timeout)

            if not await circuit.can_execute():
                remaining = circuit.recovery_timeout - (
                    time.monotonic() - circuit.last_failure_time
                )
                if fallback:
                    logger.info(
                        "Circuit %s open, using fallback for %s",
                        circuit_name,
                        func.__name__
                    )
                    return fallback(*args, **kwargs)
                raise CircuitOpenError(circuit_name, max(0, remaining))

            try:
                result = await func(*args, **kwargs)
                await circuit.record_success()
                return result
            except Exception as e:
                await circuit.record_failure(e)
                raise

        return wrapper
    return decorator


async def retry_with_backoff(
    func: Callable[..., T],
    *args: Any,
    max_attempts: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 30.0,
    exponential_base: float = 2.0,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
    on_retry: Callable[[int, Exception, float], None] | None = None,
    **kwargs: Any,
) -> T:
    """
    Retry an async function with exponential backoff.

    Args:
        func: Async function to retry
        *args: Positional arguments for func
        max_attempts: Maximum number of attempts
        initial_delay: Initial delay between retries in seconds
        max_delay: Maximum delay between retries
        exponential_base: Base for exponential backoff
        retryable_exceptions: Tuple of exception types to retry on
        on_retry: Optional callback(attempt, exception, delay) called before each retry
        **kwargs: Keyword arguments for func

    Returns:
        Result of successful function call

    Raises:
        Last exception if all attempts fail
    """
    delay = initial_delay
    last_exception: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            return await func(*args, **kwargs)
        except retryable_exceptions as e:
            last_exception = e
            if attempt >= max_attempts:
                logger.error(
                    "All %d retry attempts failed for %s: %s",
                    max_attempts,
                    func.__name__,
                    e
                )
                raise

            if on_retry:
                on_retry(attempt, e, delay)
            else:
                logger.warning(
                    "Attempt %d/%d failed for %s: %s. Retrying in %.1fs...",
                    attempt,
                    max_attempts,
                    func.__name__,
                    e,
                    delay
                )

            await asyncio.sleep(delay)
            delay = min(delay * exponential_base, max_delay)

    # Should not reach here, but satisfy type checker
    if last_exception:
        raise last_exception
    raise RuntimeError("Unexpected retry loop exit")


def with_retry(
    max_attempts: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 30.0,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
):
    """
    Decorator to add retry logic to async functions.

    Args:
        max_attempts: Maximum number of attempts
        initial_delay: Initial delay between retries
        max_delay: Maximum delay between retries
        retryable_exceptions: Exception types to retry on
    """
    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        @wraps(func)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            return await retry_with_backoff(
                func,
                *args,
                max_attempts=max_attempts,
                initial_delay=initial_delay,
                max_delay=max_delay,
                retryable_exceptions=retryable_exceptions,
                **kwargs
            )
        return wrapper
    return decorator


class GracefulDegradation:
    """
    Context manager for graceful degradation on API failures.

    Provides a fallback value when operations fail, with optional logging.
    """

    def __init__(
        self,
        fallback_value: T,
        operation_name: str = "operation",
        log_errors: bool = True,
        suppress_exceptions: tuple[type[Exception], ...] = (Exception,),
    ):
        self.fallback_value = fallback_value
        self.operation_name = operation_name
        self.log_errors = log_errors
        self.suppress_exceptions = suppress_exceptions
        self.error: Exception | None = None
        self.succeeded: bool = False

    async def __aenter__(self) -> GracefulDegradation:
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is None:
            self.succeeded = True
            return False

        if issubclass(exc_type, self.suppress_exceptions):
            self.error = exc_val
            if self.log_errors:
                logger.warning(
                    "%s failed, using fallback: %s",
                    self.operation_name,
                    exc_val
                )
            return True  # Suppress the exception

        return False  # Re-raise non-suppressed exceptions

    def get_result(self, actual_result: T | None = None) -> T:
        """Get the result, returning fallback if operation failed."""
        if self.succeeded and actual_result is not None:
            return actual_result
        return self.fallback_value


def format_api_error(
    error: Exception,
    service_name: str,
    include_retry_hint: bool = True
) -> str:
    """
    Format an API error into a user-friendly message.

    Args:
        error: The exception that occurred
        service_name: Name of the service that failed
        include_retry_hint: Whether to include a retry suggestion

    Returns:
        User-friendly error message
    """
    error_type = type(error).__name__
    error_msg = str(error)

    # Common error patterns and friendly messages
    if "rate limit" in error_msg.lower() or "429" in error_msg:
        message = f"{service_name} is rate limited. Please wait a moment before trying again."
    elif "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
        message = f"{service_name} took too long to respond."
    elif "connection" in error_msg.lower() or "network" in error_msg.lower():
        message = f"Unable to connect to {service_name}."
    elif "unauthorized" in error_msg.lower() or "401" in error_msg:
        message = f"Authentication failed with {service_name}."
    elif "forbidden" in error_msg.lower() or "403" in error_msg:
        message = f"Access denied by {service_name}."
    elif "not found" in error_msg.lower() or "404" in error_msg:
        message = f"Resource not found on {service_name}."
    elif "server error" in error_msg.lower() or "500" in error_msg or "503" in error_msg:
        message = f"{service_name} is experiencing issues."
    elif isinstance(error, CircuitOpenError):
        message = f"{service_name} is temporarily unavailable due to recent failures."
    else:
        message = f"Error communicating with {service_name}: {error_type}"

    if include_retry_hint:
        message += " Please try again later."

    return message

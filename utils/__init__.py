# Utils package for shared functionality
from utils.common import (
    split_message,
    prevent_discord_embeds,
    format_history,
    build_user_map,
)
from utils.http import (
    SharedHTTPClient,
    fetch_messages,
    download_file,
)
from utils.errors import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
    GracefulDegradation,
    format_api_error,
    get_circuit_breaker,
    retry_with_backoff,
    with_circuit_breaker,
    with_retry,
)
from utils.images import (
    get_image_mime_type,
    resize_image_if_needed,
    resize_image_from_url,
    get_image_dimensions,
    is_valid_image,
    MAX_IMAGE_SIZE_BYTES,
)
from utils.message_db import (
    MessageDB,
    get_message_db,
)

__all__ = [
    # Common utilities
    'split_message',
    'prevent_discord_embeds',
    'format_history',
    'build_user_map',
    # HTTP utilities
    'SharedHTTPClient',
    'fetch_messages',
    'download_file',
    # Error handling
    'CircuitBreaker',
    'CircuitOpenError',
    'CircuitState',
    'GracefulDegradation',
    'format_api_error',
    'get_circuit_breaker',
    'retry_with_backoff',
    'with_circuit_breaker',
    'with_retry',
    # Image utilities
    'get_image_mime_type',
    'resize_image_if_needed',
    'resize_image_from_url',
    'get_image_dimensions',
    'is_valid_image',
    'MAX_IMAGE_SIZE_BYTES',
    # Message database
    'MessageDB',
    'get_message_db',
]

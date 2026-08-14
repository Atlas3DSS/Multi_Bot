"""
Image processing utilities for handling Discord uploads.
"""
from __future__ import annotations

import io
import logging
from typing import BinaryIO

from PIL import Image

logger = logging.getLogger(__name__)

# Maximum file size in bytes (5MB)
MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024

IMAGE_FORMAT_MIME_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "GIF": "image/gif",
    "WEBP": "image/webp",
}


def get_image_mime_type(image_data: bytes, fallback: str = "image/jpeg") -> str:
    """
    Detect an image MIME type from encoded bytes.

    Discord filenames and Pillow resize output can disagree about the final
    image format, so API payloads should use the bytes as the source of truth.
    """
    try:
        with Image.open(io.BytesIO(image_data)) as img:
            image_format = (img.format or "").upper()
    except Exception as e:
        logger.warning("Failed to detect image MIME type: %s", e)
        return fallback

    return IMAGE_FORMAT_MIME_TYPES.get(image_format, fallback)


def resize_image_if_needed(
    image_data: bytes,
    max_size_bytes: int = MAX_IMAGE_SIZE_BYTES,
    quality_step: int = 5,
    min_quality: int = 20,
    scale_step: float = 0.9,
    min_scale: float = 0.1,
) -> bytes:
    """
    Resize an image if it exceeds the maximum file size.

    Maintains aspect ratio while reducing file size through:
    1. First, reducing JPEG quality (for JPEG/WebP formats)
    2. Then, scaling down dimensions if quality reduction isn't enough

    Args:
        image_data: Original image as bytes
        max_size_bytes: Maximum allowed file size in bytes (default: 5MB)
        quality_step: Amount to reduce quality each iteration (default: 5)
        min_quality: Minimum JPEG quality to use (default: 20)
        scale_step: Multiplier for scaling down dimensions (default: 0.9)
        min_scale: Minimum scale factor to apply (default: 0.1)

    Returns:
        Resized image as bytes (or original if already under limit)
    """
    # Check if already under size limit
    if len(image_data) <= max_size_bytes:
        logger.debug("Image already under size limit (%d bytes)", len(image_data))
        return image_data

    original_size = len(image_data)
    logger.info("Image exceeds size limit: %d bytes (limit: %d bytes)", original_size, max_size_bytes)

    try:
        # Open the image
        img = Image.open(io.BytesIO(image_data))
        original_format = img.format or 'PNG'
        original_mode = img.mode
        original_width, original_height = img.size

        logger.debug("Original image: %s format, %s mode, %dx%d",
                     original_format, original_mode, original_width, original_height)

        # Convert RGBA to RGB for JPEG (JPEG doesn't support transparency)
        # Keep track of whether we need to handle transparency
        has_transparency = original_mode in ('RGBA', 'LA', 'P')

        # Determine output format - prefer JPEG for photos, PNG for graphics with transparency
        if has_transparency and original_format == 'PNG':
            output_format = 'PNG'
        else:
            output_format = 'JPEG'

        # If converting to JPEG and image has transparency, convert to RGB
        working_img = img
        if output_format == 'JPEG' and original_mode in ('RGBA', 'LA', 'P'):
            # Create white background for transparency
            if original_mode == 'P':
                working_img = img.convert('RGBA')
            background = Image.new('RGB', working_img.size, (255, 255, 255))
            if working_img.mode == 'RGBA':
                background.paste(working_img, mask=working_img.split()[3])
            else:
                background.paste(working_img)
            working_img = background
        elif output_format == 'JPEG' and original_mode != 'RGB':
            working_img = img.convert('RGB')

        # Try quality reduction first (for JPEG/WebP)
        quality = 95
        current_scale = 1.0
        result_data = image_data

        while len(result_data) > max_size_bytes:
            # Try reducing quality
            if output_format in ('JPEG', 'WEBP') and quality > min_quality:
                quality -= quality_step
                quality = max(quality, min_quality)

                buffer = io.BytesIO()
                if output_format == 'JPEG':
                    working_img.save(buffer, format='JPEG', quality=quality, optimize=True)
                else:
                    working_img.save(buffer, format=output_format, quality=quality)
                result_data = buffer.getvalue()

                logger.debug("Quality %d: %d bytes", quality, len(result_data))

                if len(result_data) <= max_size_bytes:
                    break

                # If we've hit minimum quality, try scaling
                if quality <= min_quality:
                    pass  # Fall through to scaling
                else:
                    continue

            # Scale down the image
            if current_scale > min_scale:
                current_scale *= scale_step
                current_scale = max(current_scale, min_scale)

                new_width = int(original_width * current_scale)
                new_height = int(original_height * current_scale)

                # Ensure minimum dimensions
                new_width = max(new_width, 1)
                new_height = max(new_height, 1)

                # Resize from original to maintain quality
                if has_transparency and output_format == 'PNG':
                    resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                else:
                    # Re-convert for JPEG
                    temp_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                    if output_format == 'JPEG' and temp_img.mode in ('RGBA', 'LA', 'P'):
                        if temp_img.mode == 'P':
                            temp_img = temp_img.convert('RGBA')
                        background = Image.new('RGB', temp_img.size, (255, 255, 255))
                        if temp_img.mode == 'RGBA':
                            background.paste(temp_img, mask=temp_img.split()[3])
                        else:
                            background.paste(temp_img)
                        resized = background
                    elif output_format == 'JPEG' and temp_img.mode != 'RGB':
                        resized = temp_img.convert('RGB')
                    else:
                        resized = temp_img

                working_img = resized

                # Reset quality for the new size
                quality = 95 if output_format in ('JPEG', 'WEBP') else 100

                buffer = io.BytesIO()
                if output_format == 'JPEG':
                    working_img.save(buffer, format='JPEG', quality=quality, optimize=True)
                elif output_format == 'PNG':
                    working_img.save(buffer, format='PNG', optimize=True)
                else:
                    working_img.save(buffer, format=output_format)
                result_data = buffer.getvalue()

                logger.debug("Scale %.2f (%dx%d): %d bytes",
                            current_scale, new_width, new_height, len(result_data))

                if len(result_data) <= max_size_bytes:
                    break
            else:
                # Can't reduce any further
                logger.warning("Could not reduce image below %d bytes (minimum reached: %d bytes)",
                             max_size_bytes, len(result_data))
                break

        final_size = len(result_data)
        reduction_pct = ((original_size - final_size) / original_size) * 100
        logger.info("Image resized: %d -> %d bytes (%.1f%% reduction)",
                   original_size, final_size, reduction_pct)

        return result_data

    except Exception as e:
        logger.error("Failed to resize image: %s", e)
        # Return original data if resize fails
        return image_data


def get_image_dimensions(image_data: bytes) -> tuple[int, int] | None:
    """
    Get the dimensions of an image.

    Args:
        image_data: Image as bytes

    Returns:
        Tuple of (width, height) or None if image cannot be read
    """
    try:
        img = Image.open(io.BytesIO(image_data))
        return img.size
    except Exception as e:
        logger.error("Failed to get image dimensions: %s", e)
        return None


def is_valid_image(image_data: bytes) -> bool:
    """
    Check if the bytes represent a valid image.

    Args:
        image_data: Potential image as bytes

    Returns:
        True if valid image, False otherwise
    """
    try:
        img = Image.open(io.BytesIO(image_data))
        img.verify()
        return True
    except Exception:
        return False


async def resize_image_from_url(url: str, max_size_bytes: int = MAX_IMAGE_SIZE_BYTES) -> bytes | None:
    """
    Download an image from URL and resize if needed.

    Args:
        url: URL of the image to download
        max_size_bytes: Maximum allowed file size in bytes

    Returns:
        Resized image as bytes, or None on failure
    """
    from utils.http import download_file

    image_data = await download_file(url)
    if image_data is None:
        return None

    return resize_image_if_needed(image_data, max_size_bytes)

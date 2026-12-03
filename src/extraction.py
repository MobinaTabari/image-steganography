"""Standalone V2 spatial-domain RGB LSB message extraction."""

import random
import zlib
from pathlib import Path

from PIL import Image


MAGIC = b"STEG"
VERSION = 2
HEADER_BYTES = 14
HEADER_BITS = HEADER_BYTES * 8
METHOD_NAMES = {0: "sequential", 1: "prng"}


class ExtractionError(ValueError):
    """Base error for an invalid V2 extraction request or payload."""


class NoHeaderError(ExtractionError):
    """The image does not have a supported V2 header."""


class SeedRequiredError(ExtractionError):
    """A PRNG message requires the original embedding seed."""


class IntegrityError(ExtractionError):
    """The recovered payload does not match the V2 CRC32."""


def _read_bytes(values, positions):
    """Read RGB channel LSBs in MSB-first byte order."""
    result = bytearray()
    current_byte = 0
    bit_count = 0

    for position in positions:
        current_byte = (current_byte << 1) | (values[position] & 1)
        bit_count += 1
        if bit_count == 8:
            result.append(current_byte)
            current_byte = 0
            bit_count = 0

    if bit_count != 0:
        raise ExtractionError("Incomplete byte in bit sequence.")

    return bytes(result)


def _read_rgb_channels(image_path):
    """Read exact RGB bytes without modifying channel values."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as image:
        if image.format != "PNG" or image.mode != "RGB":
            raise ExtractionError("V2 extraction requires an RGB PNG image.")
        values = image.tobytes()

    if len(values) < HEADER_BITS:
        raise ExtractionError("Image is too small for the V2 header.")

    return values


def _parse_header(values):
    header = _read_bytes(values, range(HEADER_BITS))
    if header[:4] != MAGIC or header[4] != VERSION:
        raise NoHeaderError("No supported STEG V2 header was found.")

    method_id = header[5]
    if method_id not in METHOD_NAMES:
        raise NoHeaderError("Unsupported V2 embedding method.")

    payload_length = int.from_bytes(header[6:10], "big")
    expected_crc32 = int.from_bytes(header[10:14], "big")
    payload_bits = payload_length * 8

    if payload_bits > len(values) - HEADER_BITS:
        raise ExtractionError("V2 payload length exceeds image capacity.")

    return method_id, payload_length, expected_crc32, payload_bits


def extract_message(image_path, seed=None):
    """Extract and CRC32-verify a V2 Sequential or PRNG message.

    Returns a dictionary with message, method, length, and CRC verification.
    A PRNG image must be decoded using the same seed used for embedding.
    """
    values = _read_rgb_channels(image_path)
    method_id, payload_length, expected_crc32, payload_bits = _parse_header(values)

    if method_id == 0:
        positions = range(HEADER_BITS, HEADER_BITS + payload_bits)
    else:
        if seed is None:
            raise SeedRequiredError("PRNG extraction requires a seed.")
        positions = random.Random(seed).sample(
            range(HEADER_BITS, len(values)), payload_bits
        )

    payload = _read_bytes(values, positions)
    actual_crc32 = zlib.crc32(payload) & 0xFFFFFFFF

    if actual_crc32 != expected_crc32:
        raise IntegrityError("CRC32 mismatch: incorrect seed or damaged payload.")

    try:
        message = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ExtractionError("Verified payload is not valid UTF-8.") from error

    return {
        "method": METHOD_NAMES[method_id],
        "message": message,
        "payload_bytes": payload_length,
        "crc32_verified": True,
        "version": VERSION,
    }

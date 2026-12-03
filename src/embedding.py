
"""Standalone V2 LSB message embedding."""

from pathlib import Path
import random

import numpy as np
from PIL import Image

from utils import (
    create_header,
    message_to_bytes,
    message_to_bits,
    check_capacity,
    HEADER_BITS,
    SEQUENTIAL,
    PRNG,
)


def embed_message(
    image_path,
    message,
    *,
    output_path,
    method="sequential",
    seed=None,
):
    """Embed a UTF-8 message using Sequential or PRNG LSB."""

    image_path = Path(image_path)
    output_path = Path(output_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not isinstance(message, str) or not message:
        raise ValueError("Secret message cannot be empty.")

    methods = {
        "sequential": SEQUENTIAL,
        "prng": PRNG,
    }

    if method not in methods:
        raise ValueError(
            "Method must be 'sequential' or 'prng'."
        )

    if method == "prng":
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("PRNG requires an integer seed.")

    if output_path.suffix.lower() != ".png":
        raise ValueError("Output must be a PNG file.")

    if image_path.resolve() == output_path.resolve():
        raise ValueError("Output cannot overwrite the cover image.")

    # Load image as RGB without resizing it
    with Image.open(image_path) as image:
        pixels = np.array(
            image.convert("RGB"),
            dtype=np.uint8
        )

    # Prepare the original V2 message and header
    payload_bytes = message_to_bytes(message)
    payload_bits = message_to_bits(message)
    header_bits = create_header(
        payload_bytes,
        methods[method]
    )

    assert len(header_bits) == HEADER_BITS

    check_capacity(pixels, payload_bits)

    # Work with a flattened copy of RGB channels
    values = pixels.flatten().copy()

    # Embed the 112-bit header
    for index, bit in enumerate(header_bits):
        values[index] = (
            (int(values[index]) & 254) | int(bit)
        )

    # Select payload positions
    if method == "sequential":
        positions = range(
            HEADER_BITS,
            HEADER_BITS + len(payload_bits)
        )
    else:
        positions = random.Random(seed).sample(
            range(HEADER_BITS, len(values)),
            len(payload_bits)
        )

    # Embed message bits
    for position, bit in zip(positions, payload_bits):
        values[position] = (
            (int(values[position]) & 254) | int(bit)
        )

    # Rebuild and save the stego image
    stego_pixels = values.reshape(pixels.shape)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    Image.fromarray(stego_pixels).save(
        output_path,
        format="PNG"
    )

    return output_path

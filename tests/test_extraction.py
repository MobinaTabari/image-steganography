"""Run from the project root: python -m tests.test_extraction"""

import random
import string
from pathlib import Path

from src.extraction import (
    IntegrityError,
    NoHeaderError,
    SeedRequiredError,
    extract_message,
)

ROOT = Path(__file__).resolve().parents[1]
COVER = ROOT / "dataset/independent_eval/cover/independent_0000.png"
SEQUENTIAL = ROOT / "dataset/independent_eval/stego/independent_0000_sequential_30.png"
PRNG = ROOT / "dataset/independent_eval/stego/independent_0000_prng_30.png"


def main():
    for path in (COVER, SEQUENTIAL, PRNG):
        if not path.is_file():
            raise FileNotFoundError(f"Missing evaluation image: {path}")

    seq = extract_message(SEQUENTIAL)
    prng = extract_message(PRNG, seed=900002)

    # This exactly matches the independent evaluation generation code.
    payload_bytes = int((256 * 256 * 3 - 112) * 0.30 / 8)
    alphabet = string.ascii_letters + string.digits
    expected_text = "".join(
        random.Random(800002).choices(alphabet, k=payload_bytes)
    )

    assert seq["message"] == expected_text
    assert prng["message"] == expected_text
    assert seq["crc32_verified"] and prng["crc32_verified"]
    print("PASS: Sequential V2 and PRNG V2 recovered the expected message.")

    try:
        extract_message(COVER)
    except NoHeaderError:
        print("PASS: Ordinary cover image has no V2 header.")
    else:
        raise AssertionError("Unmarked cover image unexpectedly passed V2 validation.")

    try:
        extract_message(PRNG)
    except SeedRequiredError:
        print("PASS: PRNG requires a seed.")
    else:
        raise AssertionError("Missing PRNG seed was accepted.")

    try:
        extract_message(PRNG, seed=999999)
    except IntegrityError:
        print("PASS: Wrong seed rejected by CRC32.")
    else:
        raise AssertionError("Wrong PRNG seed was accepted.")

    print("ALL EXTRACTION TESTS PASSED.")


if __name__ == "__main__":
    main()

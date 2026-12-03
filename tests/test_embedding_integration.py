
"""Integration tests for V2 embedding and extraction."""

from pathlib import Path

from src.embedding import embed_message
from src.extraction import extract_message


PROJECT_ROOT = Path(__file__).resolve().parent.parent

COVER_IMAGE = PROJECT_ROOT / "notebooks" / "cover.png"

OUTPUT_DIR = (
    PROJECT_ROOT / "notebooks" / "test_outputs"
)

MESSAGE = "Hello Nelisa! Integration test. سلام دنیا!"
SEED = 12345


def run_test(method):
    """Verify exact recovery from the standalone embedder."""

    output_path = OUTPUT_DIR / f"standalone_{method}.png"

    saved_path = embed_message(
        COVER_IMAGE,
        MESSAGE,
        output_path=output_path,
        method=method,
        seed=SEED if method == "prng" else None,
    )

    assert saved_path.is_file()

    result = extract_message(
        saved_path,
        seed=SEED if method == "prng" else None,
    )

    assert result["message"] == MESSAGE
    assert result["method"] == method
    assert result["crc32_verified"] is True

    print(f"PASS: {method} embedding and extraction.")
    print(f"PASS: {method} UTF-8 message recovered.")
    print(f"PASS: {method} CRC32 verified.")


if __name__ == "__main__":
    run_test("sequential")
    run_test("prng")

    print("\nALL EMBEDDING INTEGRATION TESTS PASSED.")

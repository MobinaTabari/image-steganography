
"""Edge case tests for standalone message embedding."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.embedding import embed_message
from src.extraction import extract_message, IntegrityError


class EmbeddingEdgeCaseTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.root = Path(self.temp_dir.name)
        self.cover = self.root / "cover.png"

        Image.new(
            "RGB", (64, 64), color=(120, 80, 40)
        ).save(self.cover)

    def test_persian_message(self):
        message = "سلام دنیا! تست پروژه کارشناسی"

        for method in ("sequential", "prng"):
            with self.subTest(method=method):
                output = self.root / f"{method}.png"

                embed_message(
                    self.cover,
                    message,
                    output_path=output,
                    method=method,
                    seed=12345 if method == "prng" else None,
                )

                result = extract_message(
                    output,
                    seed=12345 if method == "prng" else None,
                )

                self.assertEqual(result["message"], message)
                self.assertTrue(result["crc32_verified"])

    def test_wrong_prng_seed(self):
        output = self.root / "wrong_seed.png"

        embed_message(
            self.cover,
            "Secret message for testing",
            output_path=output,
            method="prng",
            seed=12345,
        )

        with self.assertRaises(IntegrityError):
            extract_message(output, seed=99999)

    def test_empty_message(self):
        with self.assertRaises(ValueError):
            embed_message(
                self.cover,
                "",
                output_path=self.root / "empty.png",
            )

    def test_insufficient_capacity(self):
        with self.assertRaises(ValueError):
            embed_message(
                self.cover,
                "A" * 3000,
                output_path=self.root / "oversized.png",
            )

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            embed_message(
                self.cover,
                "Hello",
                output_path=self.root / "invalid.png",
                method="unknown",
            )

    def test_prevent_cover_overwrite(self):
        with self.assertRaises(ValueError):
            embed_message(
                self.cover,
                "Hello",
                output_path=self.cover,
            )


if __name__ == "__main__":
    unittest.main()

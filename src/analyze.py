"""Combine statistical SVM detection with independent V2 extraction."""

from pathlib import Path

from .extraction import (
    ExtractionError,
    IntegrityError,
    NoHeaderError,
    SeedRequiredError,
    extract_message,
)
from .steganalysis import detect_hidden_message


def analyze_image(image_path, seed=None):
    """Run ML detection and attempt verified V2 extraction independently."""
    result = {"image": Path(image_path).name}

    try:
        result["ml_detection"] = detect_hidden_message(image_path)
    except ValueError as error:
        # ML is currently restricted to 256x256 RGB PNG files.
        result["ml_detection"] = {
            "status": "unsupported_input", "reason": str(error)
        }

    try:
        extracted = extract_message(image_path, seed=seed)
        result["extraction"] = {"status": "verified", **extracted}
    except NoHeaderError:
        result["extraction"] = {"status": "no_supported_v2_header"}
    except SeedRequiredError:
        result["extraction"] = {"status": "seed_required"}
    except IntegrityError as error:
        result["extraction"] = {"status": "integrity_failed", "reason": str(error)}
    except ExtractionError as error:
        result["extraction"] = {"status": "invalid_input", "reason": str(error)}

    return result

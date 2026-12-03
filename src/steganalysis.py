"""Standalone SVM-based image steganalysis."""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from .features import extract_image_features_v2


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT / "models" / "svm_steganalysis_v1.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT / "models" / "svm_steganalysis_v1.json"
)


@lru_cache(maxsize=1)
def load_steganalysis_model():
    """Load the trained SVM and its feature metadata."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.is_file():
        raise FileNotFoundError(
            f"Metadata not found: {METADATA_PATH}"
        )

    # Load only trusted, locally created model files
    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    feature_names = metadata["feature_names"]

    if len(feature_names) != 18:
        raise ValueError(
            "Expected 18 model input features."
        )

    return model, metadata


def detect_hidden_message(image_path):
    """Predict whether an image contains an LSB payload."""

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as image:

        if image.format != "PNG":
            raise ValueError("Only PNG images are supported.")

        if image.size != (256, 256):
            raise ValueError(
                "Expected a 256x256 image."
            )

        if image.mode != "RGB":
            raise ValueError(
                "Expected an RGB image."
            )

    model, metadata = load_steganalysis_model()

    # Extract features in training order
    features = extract_image_features_v2(image_path)

    feature_vector = np.array([
        float(features[name])
        for name in metadata["feature_names"]
    ], dtype=np.float64).reshape(1, -1)

    if not np.isfinite(feature_vector).all():
        raise ValueError("Invalid feature values.")

    prediction = int(
        model.predict(feature_vector)[0]
    )

    decision_score = float(
        model.decision_function(feature_vector)[0]
    )

    return {
        "image": image_path.name,
        "prediction": (
            "Stego" if prediction == 1 else "Cover"
        ),
        "decision_score": round(decision_score, 4),
        "model": "SVM v1 - 18 Features"
    }
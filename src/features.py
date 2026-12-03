"""Image feature extraction for LSB steganalysis."""

import numpy as np
from PIL import Image
from pathlib import Path

HEADER_BITS = 112

from pathlib import Path
from PIL import Image
import numpy as np
import csv
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
import csv

def extract_image_features(image_path):
    """Extract 12 statistical features from an RGB image."""
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert('RGB'), dtype=np.uint8)
    values = rgb.reshape(-1)
    features = {}
    for channel_index, channel_name in enumerate(['r', 'g', 'b']):
        start = HEADER_BITS + (channel_index - HEADER_BITS) % 3
        channel = values[start::3]
        if len(channel) < 2:
            raise ValueError('Image is too small.')
        lsb = channel & 1
        second_bit = channel >> 1 & 1
        features[f'{channel_name}_lsb_one_ratio'] = float(np.mean(lsb))
        features[f'{channel_name}_lsb_neighbor_agreement'] = float(np.mean(lsb[:-1] == lsb[1:]))
        histogram = np.bincount(channel, minlength=256)
        differences = np.abs(histogram[::2].astype(np.int64) - histogram[1::2].astype(np.int64))
        features[f'{channel_name}_histogram_imbalance'] = float(differences.sum() / histogram.sum())
        features[f'{channel_name}_bitplane_agreement'] = float(np.mean(lsb == second_bit))
    return features

def extract_advanced_features(image_path):
    """Extract spatial LSB features from an RGB image."""
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert('RGB'), dtype=np.uint8)
    height, width, _ = rgb.shape
    valid_mask = np.arange(height * width * 3).reshape(height, width, 3) >= 112
    features = {}
    for channel_index, name in enumerate(['r', 'g', 'b']):
        lsb = rgb[:, :, channel_index] & 1
        valid = valid_mask[:, :, channel_index]
        horizontal_valid = valid[:, :-1] & valid[:, 1:]
        horizontal_equal = lsb[:, :-1] == lsb[:, 1:]
        features[f'{name}_horizontal_agreement'] = float(np.mean(horizontal_equal[horizontal_valid]))
        vertical_valid = valid[:-1, :] & valid[1:, :]
        vertical_equal = lsb[:-1, :] == lsb[1:, :]
        features[f'{name}_vertical_agreement'] = float(np.mean(vertical_equal[vertical_valid]))
    return features

def extract_image_features_v2(image_path):
    """Combine basic and advanced statistical features."""
    basic = extract_image_features(image_path)
    advanced = extract_advanced_features(image_path)
    return {**basic, **advanced}

def extract_residual_features(image_path):
    """Extract six residual-based features."""
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert('RGB'), dtype=np.uint8)
    height, width, _ = rgb.shape
    valid_mask = np.arange(height * width * 3).reshape(height, width, 3) >= 112
    features = {}
    for c, name in enumerate(['r', 'g', 'b']):
        channel = rgb[:, :, c].astype(np.float32)
        valid = valid_mask[:, :, c]
        prediction = (channel[:-2, 1:-1] + channel[2:, 1:-1] + channel[1:-1, :-2] + channel[1:-1, 2:]) / 4.0
        center = channel[1:-1, 1:-1]
        valid_region = valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:]
        residual = np.abs(center - prediction)[valid_region]
        if residual.size == 0:
            raise ValueError('Image is too small.')
        features[f'{name}_residual_mae'] = float(np.mean(residual) / 255.0)
        features[f'{name}_residual_near_zero_ratio'] = float(np.mean(residual <= 1.0))
    return features

def extract_image_features_v3(image_path):
    """Combine 18 existing features with six residual features."""
    previous = extract_image_features_v2(image_path)
    residual = extract_residual_features(image_path)
    return {**previous, **residual}

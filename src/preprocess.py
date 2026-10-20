"""Fixed preprocessing shared by every condition: letterbox to size x size (pad 114), BGR->RGB, scale to 0-1. No data statistics."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
from ultralytics.data.augment import LetterBox

SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # this source as loaded; saved predictions record it


def preprocess(image_path, size):
    """Return the (1, 3, size, size) float32 RGB array in [0, 1] and the original (height, width)."""
    img = cv2.imread(str(image_path))  # BGR uint8
    assert img is not None, f"cannot read {image_path}"
    shape = img.shape[:2]
    img = LetterBox(new_shape=(size, size), auto=False)(image=img)
    return np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0, shape

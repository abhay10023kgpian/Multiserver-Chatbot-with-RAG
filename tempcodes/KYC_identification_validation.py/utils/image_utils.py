import base64
import logging
from io import BytesIO
from typing import Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def bytes_to_cv2(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into an OpenCV BGR ndarray."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        # Fallback via PIL (handles some formats OpenCV cannot)
        pil = Image.open(BytesIO(image_bytes)).convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img


def to_base64_png(image_bytes: bytes) -> str:
    """Re-encode any input image to PNG base64 (safe for GPT-4o vision)."""
    pil = Image.open(BytesIO(image_bytes)).convert("RGB")
    buf = BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def resize_keep_ratio(img: np.ndarray, max_side: int = 1600) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def image_dimensions(image_bytes: bytes) -> Tuple[int, int]:
    img = bytes_to_cv2(image_bytes)
    h, w = img.shape[:2]
    return w, h

"""Lightweight layout detection using OpenCV contours.

Identifies coarse header, form-field, checkbox, and signature regions.
No ML models — pure heuristics on contours and aspect ratios.
"""
import logging
from typing import List, Dict

import cv2
import numpy as np

from utils.image_utils import bytes_to_cv2, resize_keep_ratio

logger = logging.getLogger(__name__)


class LayoutService:
    def detect(self, image_bytes: bytes) -> Dict[str, List[Dict]]:
        img = bytes_to_cv2(image_bytes)
        img = resize_keep_ratio(img, max_side=1600)
        h, w = img.shape[:2]

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 10
        )

        regions: List[Dict] = []

        regions.extend(self._detect_checkboxes(thresh))
        regions.extend(self._detect_text_blocks(thresh, w, h))
        regions.extend(self._detect_signature(gray, w, h))

        return {"regions": regions, "image_size": {"w": w, "h": h}}

    @staticmethod
    def _detect_checkboxes(thresh: np.ndarray) -> List[Dict]:
        contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if 12 <= w <= 60 and 12 <= h <= 60 and 0.7 <= w / max(h, 1) <= 1.3:
                area = cv2.contourArea(c)
                rect_area = w * h
                if rect_area > 0 and area / rect_area > 0.6:
                    out.append({"type": "checkbox", "x": int(x), "y": int(y), "w": int(w), "h": int(h)})
        # Dedupe nearby duplicates
        return _nms(out, iou_thresh=0.3)

    @staticmethod
    def _detect_text_blocks(thresh: np.ndarray, img_w: int, img_h: int) -> List[Dict]:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w < 60 or h < 12 or h > img_h * 0.3:
                continue
            region_type = "header" if y < img_h * 0.18 else "form_field"
            out.append({"type": region_type, "x": int(x), "y": int(y), "w": int(w), "h": int(h)})
        return out

    @staticmethod
    def _detect_signature(gray: np.ndarray, img_w: int, img_h: int) -> List[Dict]:
        # Heuristic: look for dense ink in the bottom-right quadrant
        y0 = int(img_h * 0.6)
        x0 = int(img_w * 0.5)
        crop = gray[y0:, x0:]
        _, binv = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        ink_ratio = float(np.count_nonzero(binv)) / max(binv.size, 1)
        if ink_ratio > 0.02:
            return [{
                "type": "signature",
                "x": x0, "y": y0,
                "w": img_w - x0, "h": img_h - y0,
            }]
        return []


def _iou(a: Dict, b: Dict) -> float:
    ax2, ay2 = a["x"] + a["w"], a["y"] + a["h"]
    bx2, by2 = b["x"] + b["w"], b["y"] + b["h"]
    inter_w = max(0, min(ax2, bx2) - max(a["x"], b["x"]))
    inter_h = max(0, min(ay2, by2) - max(a["y"], b["y"]))
    inter = inter_w * inter_h
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union else 0.0


def _nms(boxes: List[Dict], iou_thresh: float = 0.3) -> List[Dict]:
    kept: List[Dict] = []
    for box in sorted(boxes, key=lambda b: b["w"] * b["h"], reverse=True):
        if all(_iou(box, k) < iou_thresh for k in kept):
            kept.append(box)
    return kept

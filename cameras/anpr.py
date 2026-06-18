"""
cameras/anpr.py — Number plate recognition using EasyOCR.

Called from VehicleCamera when a vehicle crosses the tripwire.
Crops the vehicle bounding box, runs OCR, and returns the best plate string.

Install:  pip install easyocr
The first call downloads ~100 MB of language weights (English).
Set config.ANPR_ENABLED = False to skip entirely and save CPU.
"""

import re
import cv2
import numpy as np

import config


class ANPRReader:
    """
    Lazy-initialised EasyOCR reader.
    The reader is only loaded on first use to keep startup time fast.
    """

    def __init__(self, languages: list = None):
        self._languages = languages or ["en"]
        self._reader    = None

    def _get_reader(self):
        """Initialise EasyOCR reader on first call."""
        if self._reader is None:
            try:
                import easyocr
                self._reader = easyocr.Reader(self._languages, gpu=False, verbose=False)
            except ImportError:
                raise ImportError(
                    "easyocr is not installed. Run:  pip install easyocr\n"
                    "Or set config.ANPR_ENABLED = False to skip plate reading."
                )
        return self._reader

    def read_plate(self, frame_bgr: np.ndarray, box: np.ndarray) -> str:
        """
        Crop the vehicle bounding box from the frame and run OCR.

        Parameters
        ----------
        frame_bgr : full BGR frame
        box       : xyxy bounding box (4-element array)

        Returns
        -------
        str  — cleaned plate text, or "" if nothing confident enough was found
        """
        crop = self._crop(frame_bgr, box)
        if crop is None:
            return ""

        # Pre-process: grayscale + upscale + threshold
        gray    = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        scale   = max(1, 120 // max(gray.shape[0], 1))  # ensure at least 120 px tall
        scaled  = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        _, bw   = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        try:
            reader  = self._get_reader()
            results = reader.readtext(bw, detail=1, paragraph=False)
        except Exception:
            return ""

        # Collect all text blocks above confidence threshold
        plate_parts = []
        for (_, text, conf) in results:
            if conf >= config.ANPR_MIN_CONFIDENCE:
                cleaned = _clean_plate_text(text)
                if cleaned:
                    plate_parts.append(cleaned)

        return " ".join(plate_parts) if plate_parts else ""

    # ------------------------------------------------------------------

    @staticmethod
    def _crop(frame_bgr: np.ndarray, box: np.ndarray) -> np.ndarray | None:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        exp = config.ANPR_CROP_EXPAND_PX
        x1, y1 = max(0, x1 - exp), max(0, y1 - exp)
        x2, y2 = min(w, x2 + exp), min(h, y2 + exp)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame_bgr[y1:y2, x1:x2]


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

_PLATE_PATTERN = re.compile(r"[^A-Z0-9\-]")

def _clean_plate_text(text: str) -> str:
    """
    Normalise OCR output to plate-like characters.
    Keeps A-Z, 0-9, and hyphens; discards anything else.
    Returns empty string if result is too short to be a real plate.
    """
    upper   = text.upper().strip()
    cleaned = _PLATE_PATTERN.sub("", upper)
    # Typical Indian plates: MH12AB1234 (8-10 chars) or with spaces
    return cleaned if len(cleaned) >= 4 else ""


# ---------------------------------------------------------------------------
# Convenience — null ANPR (when config.ANPR_ENABLED is False)
# ---------------------------------------------------------------------------

class NullANPR:
    """Drop-in replacement when ANPR is disabled. Always returns empty string."""
    def read_plate(self, frame_bgr, box) -> str:
        return ""


def get_anpr() -> ANPRReader | NullANPR:
    """Factory — returns real or null ANPR based on config flag."""
    if config.ANPR_ENABLED:
        return ANPRReader()
    return NullANPR()

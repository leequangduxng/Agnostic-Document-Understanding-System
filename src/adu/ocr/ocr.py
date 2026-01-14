"""
OCR utilities for Agnostic Document Understanding (ADU).

Features
- Lightweight wrapper around pytesseract (Tesseract).
- Optional EasyOCR backend (install `easyocr`) for potentially better multi-language results.
- Functions return either plain text or structured region outputs:
    [{'text': str, 'bbox': [x, y, w, h], 'conf': float}, ...]

Usage examples
--------------
from PIL import Image
from adu.ocr.ocr import OCREngine

img = Image.open("data/sample/images/doc1.png")

# Using Tesseract (default)
ocr = OCREngine(engine="tesseract", tesseract_lang="eng")
full_text = ocr.read_text(img)
regions = ocr.read_regions(img)

# Using EasyOCR (if installed)
ocr2 = OCREngine(engine="easyocr", easyocr_langs=["en"])
regions2 = ocr2.read_regions(img)
"""

from typing import List, Dict, Optional, Tuple, Union
from dataclasses import dataclass
import logging

from PIL import Image, ImageOps, ImageFilter
import numpy as np

# try import pytesseract (required)
try:
    import pytesseract
except Exception as e:
    pytesseract = None

logger = logging.getLogger(__name__)


@dataclass
class OCRRegion:
    text: str
    bbox: List[int]  # [x, y, w, h]
    conf: float      # confidence score (0-100 or -1 if unknown)


class OCREngine:
    """
    Simple OCR engine wrapper.

    Args:
        engine: "tesseract" (default) or "easyocr"
        tesseract_lang: language(s) for pytesseract, e.g. "eng" or "eng+vie"
        easyocr_langs: list of languages for easyocr, e.g. ["en"]
        east_threshold / other params can be added later
    """

    def __init__(
        self,
        engine: str = "tesseract",
        tesseract_lang: str = "eng",
        easyocr_langs: Optional[List[str]] = None,
    ):
        engine = engine.lower()
        if engine not in {"tesseract", "easyocr"}:
            raise ValueError("engine must be 'tesseract' or 'easyocr'")

        if engine == "tesseract" and pytesseract is None:
            raise ImportError("pytesseract not found. Install with `pip install pytesseract` and ensure Tesseract is installed on PATH.")

        self.engine = engine
        self.tesseract_lang = tesseract_lang
        self.easyocr_langs = easyocr_langs or ["en"]

        # lazy init for easyocr reader
        self._easyocr_reader = None

    # --------------------
    # Utilities / Preproc
    # --------------------
    @staticmethod
    def _pil_to_numpy(image: Image.Image) -> np.ndarray:
        return np.asarray(image)

    @staticmethod
    def _normalize_image(img: Image.Image, to_gray: bool = True) -> Image.Image:
        """
        Basic preprocessing: auto-contrast, optional grayscale, slight denoise.
        """
        try:
            img = ImageOps.autocontrast(img)
            if to_gray:
                img = img.convert("L")
                # small blur to reduce noise but preserve edges
                img = img.filter(ImageFilter.MedianFilter(size=3))
        except Exception:
            # if any step fails, return original
            pass
        return img

    # --------------------
    # EasyOCR helpers
    # --------------------
    def _init_easyocr(self):
        if self._easyocr_reader is None:
            try:
                import easyocr  # type: ignore
            except Exception as e:
                raise ImportError("easyocr not installed. Install with `pip install easyocr` to use engine='easyocr'") from e
            # GPU support: easyocr will use CUDA if available
            self._easyocr_reader = easyocr.Reader(self.easyocr_langs, gpu=False)

    # --------------------
    # Public methods
    # --------------------
    def read_text(self, image: Union[Image.Image, np.ndarray], **kwargs) -> str:
        """
        Quick full-text extraction (string).
        """
        pil = image if isinstance(image, Image.Image) else Image.fromarray(image)
        pil = self._normalize_image(pil, to_gray=True)

        if self.engine == "tesseract":
            # pytesseract returns a string
            return pytesseract.image_to_string(pil, lang=self.tesseract_lang, **kwargs)
        else:
            self._init_easyocr()
            # easyocr returns list of (bbox, text, confidence)
            result = self._easyocr_reader.readtext(np.asarray(pil), detail=0)
            return "\n".join(result)

    def read_regions(self, image: Union[Image.Image, np.ndarray], min_confidence: float = 0.0) -> List[OCRRegion]:
        """
        Extract OCR regions with bounding boxes and confidence scores.

        Returns:
            List[OCRRegion]
        """
        pil = image if isinstance(image, Image.Image) else Image.fromarray(image)
        pil_proc = self._normalize_image(pil, to_gray=False)

        if self.engine == "tesseract":
            return self._tesseract_regions(pil_proc, min_confidence=min_confidence)
        else:
            return self._easyocr_regions(pil_proc, min_confidence=min_confidence)

    def read_region_crop(self, image: Union[Image.Image, np.ndarray], bbox: List[int]) -> OCRRegion:
        """
        Crop a bbox from the image and OCR it.

        bbox: [x, y, w, h]
        """
        pil = image if isinstance(image, Image.Image) else Image.fromarray(image)
        x, y, w, h = map(int, bbox)
        crop = pil.crop((x, y, x + w, y + h))
        text = self.read_text(crop)
        # confidence unknown for crop via read_text; set -1
        return OCRRegion(text=text.strip(), bbox=[x, y, w, h], conf=-1.0)

    # --------------------
    # Backend implementations
    # --------------------
    def _tesseract_regions(self, pil: Image.Image, min_confidence: float = 0.0) -> List[OCRRegion]:
        """
        Use pytesseract.image_to_data to get boxes and confidences.
        Note: confidence is returned as string values; convert to float.
        """
        assert pytesseract is not None
        data = pytesseract.image_to_data(pil, lang=self.tesseract_lang, output_type=pytesseract.Output.DICT)
        regions: List[OCRRegion] = []
        n = len(data.get("text", []))
        for i in range(n):
            txt = (data["text"][i] or "").strip()
            if txt == "":
                continue
            try:
                conf = float(data["conf"][i])
            except Exception:
                conf = -1.0
            if conf < min_confidence:
                continue
            x, y, w, h = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])
            regions.append(OCRRegion(text=txt, bbox=[x, y, w, h], conf=conf))
        return regions

    def _easyocr_regions(self, pil: Image.Image, min_confidence: float = 0.0) -> List[OCRRegion]:
        """
        Use easyocr.Reader.readtext with detail output to build OCRRegion list.
        """
        self._init_easyocr()
        arr = np.asarray(pil)
        raw = self._easyocr_reader.readtext(arr, detail=1)  # list of (bbox, text, conf)
        regions: List[OCRRegion] = []
        for bbox, text, conf in raw:
            # bbox is a list of 4 points [[x1,y1],...], convert to x,y,w,h
            xs = [int(p[0]) for p in bbox]
            ys = [int(p[1]) for p in bbox]
            x, y = min(xs), min(ys)
            w, h = max(xs) - x, max(ys) - y
            if conf < min_confidence:
                continue
            regions.append(OCRRegion(text=text.strip(), bbox=[x, y, w, h], conf=float(conf)))
        return regions

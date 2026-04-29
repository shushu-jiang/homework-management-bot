from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from datetime import datetime
from pathlib import Path

import pytesseract
from PIL import Image, ImageEnhance, ImageFilter, ImageGrab, ImageOps
import requests

from homework_bot.config import AppConfig
from homework_bot.models import ChatSnapshot

OCR_API_PROMPT = "请只提取图片中的可见文字内容，按原有阅读顺序输出纯文本，尽量保留换行，不要解释，不要总结。"


class OcrMonitor:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.debug_dir = Path("data/ocr_debug")
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        if config.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = config.tesseract_cmd

    def capture_text(self) -> ChatSnapshot:
        raw_image = ImageGrab.grab(bbox=self.config.ocr_bbox, all_screens=True)
        candidates = self._ocr_candidates(raw_image)
        normalized = max(candidates, key=self._score_text, default="")
        fingerprint = hashlib.sha1(normalized.encode("utf-8")).hexdigest()

        # Keep the latest OCR frames for visual debugging.
        raw_image.save(self.debug_dir / "latest_raw.png")
        self._preprocess(raw_image).save(self.debug_dir / "latest_processed.png")
        (self.debug_dir / "latest_candidates.txt").write_text(
            "\n\n---\n\n".join(candidates),
            encoding="utf-8",
        )

        return ChatSnapshot(
            text=normalized,
            captured_at=datetime.now(),
            fingerprint=fingerprint,
        )

    def _ocr_candidates(self, raw_image: Image.Image) -> list[str]:
        api_candidates = self._ocr_candidates_from_api(raw_image)
        if api_candidates:
            return api_candidates

        enlarged = raw_image.resize((raw_image.width * 2, raw_image.height * 2), Image.Resampling.LANCZOS)
        grayscale = ImageOps.grayscale(enlarged)
        processed = self._preprocess(raw_image)

        variants = [grayscale, ImageOps.autocontrast(grayscale), processed]
        configs = ["--psm 6", "--psm 11"]

        candidates: list[str] = []
        for image in variants:
            for config in configs:
                text = pytesseract.image_to_string(
                    image,
                    lang=self.config.ocr_language,
                    config=config,
                )
                normalized = self._normalize(text)
                if normalized and normalized not in candidates:
                    candidates.append(normalized)
        return candidates

    def _ocr_candidates_from_api(self, raw_image: Image.Image) -> list[str]:
        if not self.config.ocr_api_model or not self.config.ocr_api_key:
            return []

        try:
            text = self._ocr_with_api(raw_image)
        except Exception:
            return []

        normalized = self._normalize(text)
        return [normalized] if normalized else []

    def _ocr_with_api(self, raw_image: Image.Image) -> str:
        image_buffer = io.BytesIO()
        raw_image.save(image_buffer, format="PNG")
        image_base64 = base64.b64encode(image_buffer.getvalue()).decode("utf-8")
        image_url = f"data:image/png;base64,{image_base64}"
        payload = {
            "model": self.config.ocr_api_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_url,
                                "detail": "high",
                            },
                        },
                        {
                            "type": "text",
                            "text": OCR_API_PROMPT,
                        },
                    ],
                }
            ],
            "temperature": 0.0,
        }

        response = requests.post(
            f"{self.config.ocr_base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.config.ocr_api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.config.ocr_api_timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            text_parts = [item.get("text", "") for item in content if isinstance(item, dict)]
            return "\n".join(part for part in text_parts if part).strip()
        if isinstance(content, str):
            cleaned = content.strip()
            try:
                maybe_json = json.loads(cleaned)
                if isinstance(maybe_json, dict):
                    for key in ("text", "content", "result", "markdown"):
                        value = maybe_json.get(key)
                        if isinstance(value, str) and value.strip():
                            return value.strip()
            except json.JSONDecodeError:
                pass
            return cleaned
        return ""

    @staticmethod
    def _preprocess(image: Image.Image) -> Image.Image:
        enlarged = image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS)
        grayscale = ImageOps.grayscale(enlarged)
        contrasted = ImageOps.autocontrast(grayscale)
        sharpened = contrasted.filter(ImageFilter.SHARPEN)
        denoised = sharpened.filter(ImageFilter.MedianFilter(size=3))
        boosted = ImageEnhance.Contrast(denoised).enhance(2.2)
        thresholded = boosted.point(lambda px: 255 if px > 170 else 0)
        return thresholded

    @staticmethod
    def _normalize(text: str) -> str:
        lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
        return "\n".join(line for line in lines if line)

    @staticmethod
    def _score_text(text: str) -> tuple[int, int]:
        cjk_count = len(re.findall(r"[\u4e00-\u9fff]", text))
        return cjk_count, len(text)

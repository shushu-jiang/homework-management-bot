from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _to_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _to_int(value: str | None, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    return int(value)


def _to_float(value: str | None, default: float) -> float:
    if value is None or value == "":
        return default
    return float(value)


@dataclass(slots=True)
class AppConfig:
    ocr_region_left: int
    ocr_region_top: int
    ocr_region_width: int
    ocr_region_height: int
    ocr_poll_interval_seconds: float
    ocr_language: str
    tesseract_cmd: str | None
    ocr_api_model: str
    ocr_api_key: str
    ocr_base_url: str
    ocr_api_timeout_seconds: float
    ai_api_key: str
    ai_base_url: str
    ai_model: str
    ai_timeout_seconds: float
    store_path: Path
    reply_enabled: bool
    reply_click_x: int | None
    reply_click_y: int | None
    reply_paste_delay_seconds: float
    reply_after_text: str
    bot_trigger: str

    @property
    def ocr_bbox(self) -> tuple[int, int, int, int]:
        right = self.ocr_region_left + self.ocr_region_width
        bottom = self.ocr_region_top + self.ocr_region_height
        return (
            self.ocr_region_left,
            self.ocr_region_top,
            right,
            bottom,
        )


def load_config(dotenv_path: str | None = None) -> AppConfig:
    load_dotenv(dotenv_path=dotenv_path)

    return AppConfig(
        ocr_region_left=_to_int(os.getenv("OCR_REGION_LEFT"), 0) or 0,
        ocr_region_top=_to_int(os.getenv("OCR_REGION_TOP"), 0) or 0,
        ocr_region_width=_to_int(os.getenv("OCR_REGION_WIDTH"), 800) or 800,
        ocr_region_height=_to_int(os.getenv("OCR_REGION_HEIGHT"), 600) or 600,
        ocr_poll_interval_seconds=_to_float(os.getenv("OCR_POLL_INTERVAL_SECONDS"), 2.0),
        ocr_language=os.getenv("OCR_LANGUAGE", "chi_sim+eng"),
        tesseract_cmd=os.getenv("TESSERACT_CMD") or None,
        ocr_api_model=os.getenv("OCR_API_MODEL", "").strip(),
        ocr_api_key=os.getenv("OCR_API_KEY", os.getenv("AI_API_KEY", "")),
        ocr_base_url=os.getenv("OCR_BASE_URL", os.getenv("AI_BASE_URL", "https://api.openai.com/v1")).rstrip("/"),
        ocr_api_timeout_seconds=_to_float(os.getenv("OCR_API_TIMEOUT_SECONDS"), _to_float(os.getenv("AI_TIMEOUT_SECONDS"), 45.0)),
        ai_api_key=os.getenv("AI_API_KEY", ""),
        ai_base_url=os.getenv("AI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        ai_model=os.getenv("AI_MODEL", "gpt-4o-mini"),
        ai_timeout_seconds=_to_float(os.getenv("AI_TIMEOUT_SECONDS"), 45.0),
        store_path=Path(os.getenv("STORE_PATH", "data/homework_store.json")),
        reply_enabled=_to_bool(os.getenv("REPLY_ENABLED"), False),
        reply_click_x=_to_int(os.getenv("REPLY_CLICK_X")),
        reply_click_y=_to_int(os.getenv("REPLY_CLICK_Y")),
        reply_paste_delay_seconds=_to_float(os.getenv("REPLY_PASTE_DELAY_SECONDS"), 0.3),
        reply_after_text=os.getenv("REPLY_AFTER_TEXT", ""),
        bot_trigger=os.getenv("BOT_TRIGGER", "@bot"),
    )

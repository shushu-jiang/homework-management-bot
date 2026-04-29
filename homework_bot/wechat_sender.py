from __future__ import annotations

import time

import pyautogui
import pyperclip

from homework_bot.config import AppConfig


class WeChatSender:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        pyautogui.FAILSAFE = True

    def send_text(self, text: str) -> None:
        if not self.config.reply_enabled:
            return

        if self.config.reply_click_x is None or self.config.reply_click_y is None:
            raise RuntimeError("REPLY_ENABLED=true requires REPLY_CLICK_X and REPLY_CLICK_Y.")

        pyautogui.click(self.config.reply_click_x, self.config.reply_click_y)
        time.sleep(self.config.reply_paste_delay_seconds)

        payload = text
        if self.config.reply_after_text.strip():
            payload = f"{text.rstrip()}\n\n{self.config.reply_after_text.strip()}"

        pyperclip.copy(payload)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(self.config.reply_paste_delay_seconds)
        pyautogui.press("enter")

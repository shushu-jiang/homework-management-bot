from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from collections import deque
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import pyautogui
import requests

from homework_bot.ai_parser import AiParser, format_context_messages, score_course_hint, score_homework_hint
from homework_bot.config import load_config
from homework_bot.homework_store import HomeworkStore
from homework_bot.ocr_monitor import OcrMonitor
from homework_bot.school_week import beijing_now, current_school_week_at, previous_school_week
from homework_bot.wechat_sender import WeChatSender

BOT_HELP_TEXT = """可用指令：

@bot 本周作业
@bot 上周作业
@bot 明天课程
@bot 删除作业 作业关键词
@bot 帮助

记录作业时建议这样发：
周三视听说作业：听力新闻
@bot

或者：
@bot 周三视听说作业：听力新闻
""".strip()

QUERY_HOMEWORK_PHRASES = ("本周作业", "上周作业", "查看作业", "查看本周作业", "查看上周作业", "这周作业")
QUERY_TOMORROW_PHRASES = ("明天课程", "查看明天课程", "明天上课", "明天上什么课")
HELP_PHRASES = ("帮助", "help", "指令", "命令")
COMMAND_INTENTS = {"query_homework", "query_tomorrow", "help", "delete_homework"}

COMMAND_ALIASES = {
    "本周作业": "this_week_summary",
    "查看本周作业": "this_week_summary",
    "查看作业": "this_week_summary",
    "这周作业": "this_week_summary",
    "上周作业": "last_week_summary",
    "查看上周作业": "last_week_summary",
    "明天课程": "tomorrow_reminder",
    "查看明天课程": "tomorrow_reminder",
    "明天上课": "tomorrow_reminder",
    "明天上什么课": "tomorrow_reminder",
    "帮助": "help",
    "help": "help",
    "指令": "help",
    "命令": "help",
}

TRIGGER_FUZZY_PATTERN = re.compile(r"@?\s*b[o0]t\b", re.IGNORECASE)
DEBUG_LOG_PATH = Path("data/debug_listener.log")
MESSAGE_CACHE_SIZE = 10
CONTEXT_WINDOW_SIZE = 5
INTENT_LABELS = {
    "add_homework",
    "delete_homework",
    "query_homework",
    "query_tomorrow",
    "help",
    "unknown",
}
INTENT_SYSTEM_PROMPT = """你是一个指令分类器。

任务：
判断用户意图。

分类：
- add_homework
- delete_homework
- query_homework
- query_tomorrow
- help
- unknown

要求：
- 只输出一个分类标签
- 不要解释
- 不允许编造
""".strip()


def _find_last_trigger_span(full_text: str, trigger: str) -> tuple[int, int]:
    exact_index = full_text.rfind(trigger)
    if exact_index >= 0:
        return exact_index, exact_index + len(trigger)

    matches = list(TRIGGER_FUZZY_PATTERN.finditer(full_text))
    if not matches:
        return -1, -1
    return matches[-1].start(), matches[-1].end()


def _split_after_last_trigger(full_text: str, trigger: str) -> str:
    _, end_index = _find_last_trigger_span(full_text, trigger)
    if end_index < 0:
        return full_text
    return full_text[end_index:]


def extract_message_lines(full_text: str) -> list[str]:
    lines: list[str] = []
    for raw_line in full_text.splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line:
            continue
        if lines and lines[-1] == line:
            continue
        lines.append(line)
    return lines


def _normalize_line_for_compare(text: str) -> str:
    return re.sub(r"\s+", "", text).strip().lower()


def _same_line(left: str, right: str) -> bool:
    if left == right:
        return True
    normalized_left = _normalize_line_for_compare(left)
    normalized_right = _normalize_line_for_compare(right)
    if not normalized_left or not normalized_right:
        return False
    if normalized_left == normalized_right:
        return True
    return SequenceMatcher(None, normalized_left, normalized_right).ratio() >= 0.92


def trim_text_before_reply_marker(full_text: str, marker: str) -> str:
    if not marker.strip():
        return full_text

    lines = extract_message_lines(full_text)
    if not lines:
        return full_text

    marker_index = -1
    marker_norm = _normalize_line_for_compare(marker)
    for index, line in enumerate(lines):
        line_norm = _normalize_line_for_compare(line)
        if not line_norm:
            continue
        if marker_norm in line_norm or line_norm in marker_norm:
            marker_index = index
            continue
        if SequenceMatcher(None, marker_norm, line_norm).ratio() >= 0.8:
            marker_index = index

    if marker_index < 0:
        return full_text

    remaining = lines[marker_index + 1 :]
    return "\n".join(remaining)


def extract_incremental_lines(previous_lines: list[str], current_lines: list[str], trigger: str) -> list[str]:
    if not previous_lines:
        for index, line in enumerate(current_lines):
            if _find_last_trigger_span(line, trigger)[0] >= 0:
                return current_lines[max(0, index - 3) : index + 2]
        return []
    if not current_lines:
        return []

    max_overlap = min(len(previous_lines), len(current_lines))
    for size in range(max_overlap, 0, -1):
        previous_suffix = previous_lines[-size:]
        current_prefix = current_lines[:size]
        if all(_same_line(left, right) for left, right in zip(previous_suffix, current_prefix)):
            return current_lines[size:]

    previous_norm = {_normalize_line_for_compare(line) for line in previous_lines}
    incremental: list[str] = []
    for line in current_lines[-4:]:
        normalized = _normalize_line_for_compare(line)
        if normalized and normalized not in previous_norm:
            incremental.append(line)
    return incremental


def append_message_cache(
    message_cache: deque[tuple[datetime, str]],
    lines: list[str],
    captured_at: datetime,
    trigger: str,
) -> None:
    for line in lines:
        if _find_last_trigger_span(line, trigger)[0] >= 0:
            continue
        recent_tail = [cached for _, cached in list(message_cache)[-3:]]
        if any(_same_line(line, cached) for cached in recent_tail):
            continue
        message_cache.append((captured_at, line))


def build_context_messages(
    recent_messages: deque[tuple[datetime, str]],
    current_lines: list[str],
    new_lines: list[str],
    trigger: str,
) -> list[str]:
    trigger_index = -1
    for index, line in enumerate(current_lines):
        if _find_last_trigger_span(line, trigger)[0] >= 0:
            trigger_index = index
    if trigger_index < 0:
        return []

    history_lines = [text for _, text in list(recent_messages)[-CONTEXT_WINDOW_SIZE:]]
    current_window = current_lines[max(0, trigger_index - CONTEXT_WINDOW_SIZE) : trigger_index + 2]
    if not new_lines and current_window:
        new_lines = current_window

    merged: list[str] = []
    for line in history_lines + current_window + new_lines:
        if line and line not in merged:
            merged.append(line)

    if not merged:
        return []

    trigger_positions = [index for index, line in enumerate(merged) if _find_last_trigger_span(line, trigger)[0] >= 0]
    trigger_position = trigger_positions[-1] if trigger_positions else len(merged) - 1
    merged = [
        line
        for index, line in enumerate(merged)
        if _find_last_trigger_span(line, trigger)[0] < 0 or index == trigger_position
    ]
    if not merged:
        return []
    trigger_position = next(
        (index for index, line in enumerate(merged) if _find_last_trigger_span(line, trigger)[0] >= 0),
        len(merged) - 1,
    )

    scored: list[tuple[float, int, str]] = []
    for index, line in enumerate(merged):
        distance = abs(index - trigger_position)
        distance_score = max(0.0, 2.5 - distance * 0.6)
        score = score_homework_hint(line) + score_course_hint(line) + distance_score
        if _find_last_trigger_span(line, trigger)[0] >= 0:
            score += 0.5
        scored.append((score, index, line))

    top_count = min(4, max(2, len(merged)))
    selected_indexes = {index for _, index, _ in sorted(scored, key=lambda item: (-item[0], item[1]))[:top_count]}
    return [line for index, line in enumerate(merged) if index in selected_indexes]


def stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _contains_any_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in text for phrase in phrases)


def detect_intent_rule(text: str) -> str | None:
    normalized = " ".join(text.split())
    if "删除" in normalized:
        return "delete_homework"
    if _contains_any_phrase(normalized, QUERY_HOMEWORK_PHRASES):
        return "query_homework"
    if _contains_any_phrase(normalized, QUERY_TOMORROW_PHRASES):
        return "query_tomorrow"
    if _contains_any_phrase(normalized.lower(), HELP_PHRASES):
        return "help"
    return None


def detect_intent_ai(context: str) -> str:
    config = load_config()
    if not config.ai_api_key:
        return "unknown"

    payload = {
        "model": config.ai_model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": f"输入：\n{context}"},
        ],
    }

    response = requests.post(
        f"{config.ai_base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {config.ai_api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=config.ai_timeout_seconds,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    label = str(content).strip().lower()
    return label if label in INTENT_LABELS else "unknown"


def detect_intent(context: str, trigger: str) -> str:
    rule_intent = detect_intent_rule(context)
    if rule_intent:
        return rule_intent

    try:
        ai_intent = detect_intent_ai(context)
    except Exception:
        ai_intent = "unknown"

    if ai_intent != "unknown":
        return ai_intent

    if _find_last_trigger_span(context, trigger)[0] >= 0:
        return "add_homework"
    return "unknown"


def extract_delete_argument(trigger_text: str, trigger: str) -> str:
    command_text = _split_after_last_trigger(trigger_text, trigger)
    compact = " ".join(command_text.split()).strip()
    match = re.match(r"^删除\s*作业[\s：:,-]*(.+)$", compact, flags=re.IGNORECASE)
    return match.group(1).strip() if match else ""


def detect_bot_command(trigger_text: str, trigger: str) -> tuple[str | None, str]:
    start_index, _ = _find_last_trigger_span(trigger_text, trigger)
    if start_index < 0:
        return None, ""

    command_text = _split_after_last_trigger(trigger_text, trigger)
    compact = " ".join(command_text.split()).strip()
    if not compact:
        return None, ""

    delete_match = re.match(r"^删除\s*作业[\s：:,-]*(.+)$", compact, flags=re.IGNORECASE)
    if delete_match:
        return "delete_homework", delete_match.group(1).strip()

    normalized = compact.strip("：: ").lower()
    if not normalized:
        return None, ""

    for phrase, command in COMMAND_ALIASES.items():
        if normalized == phrase or normalized.startswith(f"{phrase} "):
            return command, ""
    return None, ""


def build_command_response(
    store: HomeworkStore,
    command: str,
    moment: datetime,
    argument: str = "",
) -> str:
    if command == "help":
        return BOT_HELP_TEXT
    if command == "last_week_summary":
        iso_year, iso_week = previous_school_week(moment)
        return store.weekly_summary(iso_year, iso_week, "📚 上周作业")
    if command == "this_week_summary":
        iso_year, iso_week = current_school_week_at(moment)
        return store.weekly_summary(iso_year, iso_week, "📚 本周作业")
    if command == "tomorrow_reminder":
        return store.tomorrow_reminder(moment=moment)
    if command == "delete_homework":
        removed = store.delete_homework(argument, *current_school_week_at(moment))
        if not removed:
            return f"未找到匹配作业：{argument or '未提供关键词'}"

        lines = [f"已删除 {len(removed)} 条作业："]
        for item in removed:
            lines.append(f"- {item.weekday} / {item.subject} - {item.homework}")
        return "\n".join(lines)
    raise ValueError(f"Unknown command: {command}")


def resolve_command_from_intent(intent: str, trigger_text: str, trigger: str) -> tuple[str | None, str]:
    command, command_argument = detect_bot_command(trigger_text, trigger)
    if command:
        return command, command_argument

    if intent == "query_homework":
        return ("last_week_summary" if "上周" in trigger_text else "this_week_summary"), ""
    if intent == "query_tomorrow":
        return "tomorrow_reminder", ""
    if intent == "help":
        return "help", ""
    if intent == "delete_homework":
        return "delete_homework", extract_delete_argument(trigger_text, trigger)
    return None, ""


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}")


def debug_log(message: str) -> None:
    DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with DEBUG_LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(f"[{timestamp}] {message}\n")


def monitor_loop() -> None:
    config = load_config()
    monitor = OcrMonitor(config)
    parser = AiParser(config)
    store = HomeworkStore(config.store_path)
    sender = WeChatSender(config)

    last_snapshot_fingerprint = ""
    last_trigger_hash = ""
    recent_messages: deque[tuple[datetime, str]] = deque(maxlen=MESSAGE_CACHE_SIZE)
    previous_visible_lines: list[str] = []

    log("Homework OCR bot started.")
    log(f"OCR region: {config.ocr_bbox}")
    log(f"Trigger: {config.bot_trigger}")
    debug_log(f"START region={config.ocr_bbox} trigger={config.bot_trigger}")

    while True:
        try:
            snapshot = monitor.capture_text()
            if snapshot.fingerprint == last_snapshot_fingerprint:
                time.sleep(config.ocr_poll_interval_seconds)
                continue

            last_snapshot_fingerprint = snapshot.fingerprint
            filtered_text = trim_text_before_reply_marker(snapshot.text, config.reply_after_text)
            current_lines = extract_message_lines(filtered_text)
            new_lines = extract_incremental_lines(previous_visible_lines, current_lines, config.bot_trigger)
            previous_visible_lines = current_lines
            debug_log(f"SNAPSHOT text={snapshot.text[-300:]!r}")
            if filtered_text != snapshot.text:
                debug_log(f"SNAPSHOT filtered_text={filtered_text[-300:]!r}")
            debug_log(f"SNAPSHOT new_lines={new_lines!r}")
            if not new_lines:
                time.sleep(config.ocr_poll_interval_seconds)
                continue

            context_lines = build_context_messages(recent_messages, current_lines, new_lines, config.bot_trigger)
            append_message_cache(recent_messages, new_lines, snapshot.captured_at, config.bot_trigger)
            if not context_lines:
                time.sleep(config.ocr_poll_interval_seconds)
                continue

            trigger_text = format_context_messages(context_lines)
            trigger_hash = stable_hash(trigger_text)
            if trigger_hash == last_trigger_hash:
                time.sleep(config.ocr_poll_interval_seconds)
                continue

            last_trigger_hash = trigger_hash
            debug_log(f"TRIGGER context_lines={context_lines!r}")
            moment = beijing_now()
            intent = detect_intent(trigger_text, config.bot_trigger)
            debug_log(f"INTENT intent={intent}")
            if intent in COMMAND_INTENTS:
                command, command_argument = resolve_command_from_intent(intent, trigger_text, config.bot_trigger)
                log(f"Command detected: {command}.")
                debug_log(f"COMMAND command={command} argument={command_argument!r}")
                outgoing_text = build_command_response(store, command, moment, command_argument)
            elif intent == "add_homework" and config.ai_api_key:
                log("New trigger detected. Parsing homework.")
                parsed = parser.parse_homework(trigger_text, trigger_hash, moment)
                debug_log(f"PARSED entries={[ (e.weekday, e.subject, e.homework) for e in parsed.entries ]!r}")
                new_items = store.save_entries(parsed.entries)
                debug_log(f"SAVED new_items={[ (e.weekday, e.subject, e.homework) for e in new_items ]!r}")

                iso_year, iso_week = current_school_week_at(moment)
                outgoing_text = store.weekly_summary(iso_year, iso_week)

                if new_items:
                    log(f"Saved {len(new_items)} new homework item(s).")
                else:
                    log("No new homework item was added.")
            elif intent == "add_homework":
                log("New trigger detected. Forwarding OCR text directly.")
                outgoing_text = trigger_text
            else:
                log("Intent unknown. Falling back to current week summary.")
                outgoing_text = build_command_response(store, "this_week_summary", moment)

            sender.send_text(outgoing_text)
            log("Outgoing message handled.")
        except KeyboardInterrupt:
            log("Stop signal received.")
            raise
        except Exception as exc:
            log(f"Run failed: {exc}")
            debug_log(f"ERROR {exc!r}")

        time.sleep(config.ocr_poll_interval_seconds)


def preview_ocr() -> None:
    config = load_config()
    monitor = OcrMonitor(config)
    snapshot = monitor.capture_text()
    log(f"OCR region: {config.ocr_bbox}")
    print(snapshot.text or "[empty]")


def print_mouse_position() -> None:
    log("Printing mouse position. Press Ctrl+C to stop.")
    try:
        while True:
            x, y = pyautogui.position()
            print(f"\rMouse position: x={x}, y={y}", end="", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print()
        raise


def preview_tomorrow_reminder() -> None:
    config = load_config()
    store = HomeworkStore(config.store_path)
    print(store.tomorrow_reminder(moment=beijing_now()))


def send_tomorrow_reminder() -> None:
    config = load_config()
    store = HomeworkStore(config.store_path)
    sender = WeChatSender(config)
    reminder_text = store.tomorrow_reminder(moment=beijing_now())
    sender.send_text(reminder_text)
    log("Tomorrow reminder sent.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WeChat homework OCR helper")
    parser.add_argument(
        "command",
        nargs="?",
        default="monitor",
        choices=[
            "monitor",
            "ocr-preview",
            "mouse-pos",
            "tomorrow-reminder",
            "send-tomorrow-reminder",
        ],
        help="monitor, ocr-preview, mouse-pos, tomorrow-reminder, or send-tomorrow-reminder",
    )
    return parser


def run() -> None:
    args = build_parser().parse_args()
    if args.command == "ocr-preview":
        preview_ocr()
        return
    if args.command == "mouse-pos":
        print_mouse_position()
        return
    if args.command == "tomorrow-reminder":
        preview_tomorrow_reminder()
        return
    if args.command == "send-tomorrow-reminder":
        send_tomorrow_reminder()
        return
    monitor_loop()


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        sys.exit(0)

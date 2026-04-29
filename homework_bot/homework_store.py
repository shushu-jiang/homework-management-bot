from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from difflib import get_close_matches
from pathlib import Path

from homework_bot.models import HomeworkEntry
from homework_bot.school_week import previous_school_week, previous_school_week_for_day

MONDAY = "周一"
TUESDAY = "周二"
WEDNESDAY = "周三"
THURSDAY = "周四"
FRIDAY = "周五"
SATURDAY = "周六"
SUNDAY = "周日"
UNSPECIFIED = "未指定"
NO_HOMEWORK = "无作业"
TITLE = "📚 本周作业"
REMINDER_TITLE = "📌 明日课程提醒"
LAST_WEEK_TITLE = "📚 上周所有作业"
JOINER = "；"

WEEKDAY_ORDER = {
    MONDAY: 1,
    TUESDAY: 2,
    WEDNESDAY: 3,
    THURSDAY: 4,
    FRIDAY: 5,
    SATURDAY: 6,
    SUNDAY: 7,
    UNSPECIFIED: 8,
}

SCHEDULE = {
    MONDAY: ["英汉笔译", "英语口语"],
    TUESDAY: ["词汇学", "英美文化", "形势与政策"],
    WEDNESDAY: ["综合英语", "英语写作"],
    THURSDAY: ["影视鉴赏", "体育"],
    FRIDAY: ["英语视听说", "英语阅读"],
}

DATE_TO_WEEKDAY = {
    0: MONDAY,
    1: TUESDAY,
    2: WEDNESDAY,
    3: THURSDAY,
    4: FRIDAY,
    5: SATURDAY,
    6: SUNDAY,
}

REMINDER_TODAY_INDEXES = {6, 0, 1, 2, 3}

SUBJECT_ALIASES = {
    "英语词汇学": "词汇学",
    "词汇": "词汇学",
    "英语口语": "英语口语",
    "口语": "英语口语",
    "英语视听说": "英语视听说",
    "视听说": "英语视听说",
    "听说": "英语视听说",
    "英语阅读": "英语阅读",
    "阅读": "英语阅读",
    "英美文化": "英美文化",
    "英美": "英美文化",
    "综合英语": "综合英语",
    "综合": "综合英语",
    "综合教程": "综合英语",
    "综合英语课": "综合英语",
    "英汉笔译": "英汉笔译",
    "笔译": "英汉笔译",
    "英汉翻译": "英汉笔译",
    "翻译": "英汉笔译",
    "英语写作": "英语写作",
    "写作": "英语写作",
    "英语作文": "英语写作",
    "作文课": "英语写作",
    "影视鉴赏": "影视鉴赏",
    "影视": "影视鉴赏",
    "电影赏析": "影视鉴赏",
    "电影赏析课": "影视鉴赏",
    "形势与政策": "形势与政策",
    "形策": "形势与政策",
    "形势政策": "形势与政策",
    "构词": "词汇学",
    "时政课": "形势与政策",
    "体育": "体育",
}


def normalize_subject(subject: str) -> str:
    cleaned = subject.strip()
    if not cleaned:
        return cleaned
    if cleaned in SUBJECT_ALIASES:
        return SUBJECT_ALIASES[cleaned]

    for alias, canonical in SUBJECT_ALIASES.items():
        if alias and alias in cleaned:
            return canonical

    return cleaned


def scheduled_subjects() -> list[str]:
    subjects: list[str] = []
    for day_subjects in SCHEDULE.values():
        subjects.extend(day_subjects)
    return subjects


def subject_weekday(subject: str) -> str:
    for weekday, day_subjects in SCHEDULE.items():
        if subject in day_subjects:
            return weekday
    return UNSPECIFIED


def match_course_candidate(course_hint: str, cutoff: float = 0.75) -> tuple[str, str, float]:
    cleaned = normalize_subject(course_hint or "").strip()
    if not cleaned:
        return "", UNSPECIFIED, 0.0

    all_subjects = scheduled_subjects()
    if cleaned in all_subjects:
        return cleaned, subject_weekday(cleaned), 1.0

    for alias, canonical in SUBJECT_ALIASES.items():
        if alias and alias in cleaned:
            confidence = 0.98 if cleaned == alias else 0.9
            return canonical, subject_weekday(canonical), confidence

    alias_match = get_close_matches(cleaned, list(SUBJECT_ALIASES.keys()), n=1, cutoff=cutoff)
    if alias_match:
        canonical = SUBJECT_ALIASES[alias_match[0]]
        confidence = max(cutoff, 0.78)
        return canonical, subject_weekday(canonical), confidence

    subject_match = get_close_matches(cleaned, all_subjects, n=1, cutoff=cutoff)
    if subject_match:
        canonical = subject_match[0]
        confidence = max(cutoff, 0.78)
        return canonical, subject_weekday(canonical), confidence

    return cleaned, UNSPECIFIED, 0.0


class HomeworkStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load_all(self) -> list[HomeworkEntry]:
        if not self.path.exists():
            return []

        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return [HomeworkEntry.from_dict(item) for item in raw]

    def save_entries(self, entries: list[HomeworkEntry]) -> list[HomeworkEntry]:
        existing = self.load_all()
        known_keys = {
            (
                item.iso_year,
                item.iso_week,
                item.weekday,
                normalize_subject(item.subject),
                item.homework,
            )
            for item in existing
        }
        known_trigger_keys = {
            (
                item.source_trigger_hash,
                normalize_subject(item.subject),
                item.homework,
            )
            for item in existing
            if item.source_trigger_hash
        }

        new_items: list[HomeworkEntry] = []
        for entry in entries:
            matched_subject, matched_weekday, confidence = match_course_candidate(entry.subject)
            if confidence >= 0.75:
                entry.subject = matched_subject
                entry.weekday = matched_weekday
            else:
                entry.subject = normalize_subject(entry.subject)

            if not entry.subject.strip() or not entry.homework.strip():
                continue

            key = (entry.iso_year, entry.iso_week, entry.weekday, entry.subject, entry.homework)
            trigger_key = (entry.source_trigger_hash, entry.subject, entry.homework)
            if key in known_keys:
                continue
            if entry.source_trigger_hash and trigger_key in known_trigger_keys:
                continue

            existing.append(entry)
            new_items.append(entry)
            known_keys.add(key)
            if entry.source_trigger_hash:
                known_trigger_keys.add(trigger_key)

        payload = [item.to_dict() for item in existing]
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return new_items

    def delete_homework(self, query: str, iso_year: int, iso_week: int) -> list[HomeworkEntry]:
        entries = self.load_all()
        normalized_query = self._normalize_search_text(query)
        if not normalized_query:
            return []

        week_matches = [
            item
            for item in entries
            if item.iso_year == iso_year
            and item.iso_week == iso_week
            and normalized_query in self._entry_search_text(item)
        ]
        matches = week_matches or [
            item
            for item in entries
            if normalized_query in self._entry_search_text(item)
        ]
        if not matches:
            return []

        remaining = [item for item in entries if item not in matches]
        self.path.write_text(
            json.dumps([item.to_dict() for item in remaining], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return matches

    def weekly_summary(self, iso_year: int, iso_week: int, title: str | None = None) -> str:
        entries = [
            item
            for item in self.load_all()
            if item.iso_year == iso_year and item.iso_week == iso_week
        ]

        grouped = self._group_week(entries)
        lines = [title or TITLE, ""]

        for weekday in [MONDAY, TUESDAY, WEDNESDAY, THURSDAY, FRIDAY]:
            lines.append(f"{weekday}：")
            day_courses = SCHEDULE[weekday]
            day_items = grouped.get(weekday, {})

            if not day_items:
                lines.append(f"  {NO_HOMEWORK}")
                lines.append("")
                continue

            for subject in day_courses:
                homework_texts = day_items.get(subject, [])
                if homework_texts:
                    lines.append(f"  {subject} - {JOINER.join(homework_texts)}")
                else:
                    lines.append(f"  {subject} - {NO_HOMEWORK}")

            extras = [(subject, texts) for subject, texts in day_items.items() if subject not in day_courses]
            for subject, texts in extras:
                lines.append(f"  {subject} - {JOINER.join(texts)}")

            lines.append("")

        unspecified_items = grouped.get(UNSPECIFIED, {})
        if unspecified_items:
            lines.append(f"{UNSPECIFIED}：")
            for subject, texts in unspecified_items.items():
                lines.append(f"  {subject} - {JOINER.join(texts)}")

        return "\n".join(lines).rstrip()

    def tomorrow_reminder(self, today: date | None = None, moment: datetime | None = None) -> str:
        if moment is not None:
            today = moment.date()
            iso_year, iso_week = previous_school_week(moment)
        else:
            today = today or date.today()
            iso_year, iso_week = previous_school_week_for_day(today)

        if today.weekday() not in REMINDER_TODAY_INDEXES:
            return "今天不在提醒范围内。"

        tomorrow = today + timedelta(days=1)
        tomorrow_weekday = DATE_TO_WEEKDAY[tomorrow.weekday()]
        tomorrow_courses = SCHEDULE.get(tomorrow_weekday, [])
        if not tomorrow_courses:
            return "明天没有排课。"

        entries = [
            item
            for item in self.load_all()
            if item.iso_year == iso_year
            and item.iso_week == iso_week
            and item.weekday == tomorrow_weekday
        ]
        grouped = self._group_week(entries).get(tomorrow_weekday, {})

        lines = [
            REMINDER_TITLE,
            "",
            f"明天是{tomorrow_weekday}，需要上的课：",
        ]
        for subject in tomorrow_courses:
            lines.append(f"- {subject}")

        lines.extend(["", f"上周{tomorrow_weekday}作业情况："])
        for subject in tomorrow_courses:
            homework_texts = grouped.get(subject, [])
            if homework_texts:
                lines.append(f"- {subject} - {JOINER.join(homework_texts)}")
            else:
                lines.append(f"- {subject} - {NO_HOMEWORK}")

        extra_subjects = [subject for subject in grouped if subject not in tomorrow_courses]
        for subject in extra_subjects:
            lines.append(f"- {subject} - {JOINER.join(grouped[subject])}")

        lines.extend(["", self.weekly_summary(iso_year, iso_week, LAST_WEEK_TITLE)])
        return "\n".join(lines)

    def _group_week(self, entries: list[HomeworkEntry]) -> dict[str, dict[str, list[str]]]:
        grouped: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for entry in sorted(entries, key=lambda item: WEEKDAY_ORDER.get(item.weekday, 99)):
            weekday = entry.weekday or UNSPECIFIED
            subject = normalize_subject(entry.subject)
            homework = entry.homework.strip()
            if not homework:
                continue
            if homework not in grouped[weekday][subject]:
                grouped[weekday][subject].append(homework)
        return grouped

    @staticmethod
    def _normalize_search_text(text: str) -> str:
        lowered = text.lower().replace("@bot", " ")
        lowered = re.sub(r"删除\s*作业", " ", lowered)
        lowered = re.sub(r"[，。；、：:,.!?！？\-\s]", "", lowered)
        return lowered.strip()

    @classmethod
    def _entry_search_text(cls, entry: HomeworkEntry) -> str:
        joined = " ".join(
            [
                entry.weekday,
                normalize_subject(entry.subject),
                entry.homework,
                entry.source_excerpt,
            ]
        )
        return cls._normalize_search_text(joined)

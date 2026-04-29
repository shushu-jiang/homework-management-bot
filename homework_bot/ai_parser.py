from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from datetime import datetime

import requests

from homework_bot.config import AppConfig
from homework_bot.homework_store import SUBJECT_ALIASES, match_course_candidate, normalize_subject
from homework_bot.models import HomeworkEntry, ParsedHomework
from homework_bot.school_week import current_school_week_at, to_beijing

UNSPECIFIED = "未指定"
UNCATEGORIZED = "待整理"
UNKNOWN_HOMEWORK_MARKERS = {"作业内容不详", "内容不详", "未说明", "未知", "无"}

HOMEWORK_KEYWORDS = (
    "作业",
    "页",
    "p",
    "听力",
    "阅读",
    "翻译",
    "练习",
    "课后",
    "背诵",
    "预习",
    "完成",
    "朗读",
    "视频",
    "新闻",
    "题",
    "ppt",
    "docx",
    "pdf",
)

COMMAND_KEYWORDS = ("本周作业", "上周作业", "明天课程", "帮助", "删除作业")
DETAIL_MARKERS = (
    "文件命名",
    "文件名称",
    "学号",
    "姓名",
    "构词",
    "发给学委",
    "电子版",
    "实践分数",
    "不交作业",
    "截止",
)

SYSTEM_PROMPT = """
你是一个作业抽取器，只能从原文中抽取信息，不能猜测，不能补充不存在的信息。

任务要求：
1. 输入内容是连续聊天记录，可能分多条消息发送。
2. 你只提取两个字段：
   - course：课程名称原文或最贴近的课程短语
   - homework：明确出现的作业内容
3. 绝对不要输出 weekday、时间、周几、日期等字段。
4. 如果无法确定课程名称，则 course 返回 null。
5. 如果无法确定作业内容，则 homework 返回 null。
6. 禁止编造、禁止补充、禁止把“无作业”当成作业。
7. 输出必须是严格 JSON，且只能是下面格式：
{
  "course": "课程名或 null",
  "homework": "作业内容或 null"
}
""".strip()

HOMEWORK_JSON_SCHEMA = {
    "name": "homework_extract",
    "schema": {
        "type": "object",
        "properties": {
            "course": {
                "type": ["string", "null"],
                "description": "课程名称原文或最贴近的课程短语。",
            },
            "homework": {
                "type": ["string", "null"],
                "description": "明确出现的作业内容。",
            },
        },
        "required": ["course", "homework"],
        "additionalProperties": False,
    },
}


def score_homework_hint(text: str) -> float:
    cleaned = _normalize_text(text)
    if not cleaned:
        return 0.0

    lowered = cleaned.lower()
    score = 0.0
    if any(command in cleaned for command in COMMAND_KEYWORDS):
        score -= 3.0
    for keyword in HOMEWORK_KEYWORDS:
        if keyword in lowered:
            score += 1.4
    if re.search(r"\bp\s*\d+", lowered):
        score += 2.0
    if re.search(r"\d+\s*[-、,.，]\s*\d+", cleaned):
        score += 1.2
    if re.search(r"\.(docx|pdf|ppt|pptx)\b", lowered):
        score += 1.5
    return max(score, 0.0)


def score_course_hint(text: str) -> float:
    cleaned = _normalize_text(text)
    if not cleaned:
        return 0.0

    subject, weekday, confidence = match_course_candidate(cleaned)
    if not subject or weekday == UNSPECIFIED:
        return 0.0

    score = confidence * 4.0
    if len(cleaned) <= 12:
        score += 0.8
    return score


def format_context_messages(messages: list[str]) -> str:
    lines = [_normalize_text(line) for line in messages if _normalize_text(line)]
    body = "\n".join(f"{index}. {line}" for index, line in enumerate(lines, start=1))
    return f"以下是连续聊天记录：\n\n{body}" if body else "以下是连续聊天记录："


class LLMClient(ABC):
    @abstractmethod
    def parse(self, text: str) -> dict:
        raise NotImplementedError


class OpenAICompatibleLLMClient(LLMClient):
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def parse(self, text: str) -> dict:
        payload = {
            "model": self.config.ai_model,
            "temperature": 0.1,
            "response_format": {
                "type": "json_schema",
                "json_schema": HOMEWORK_JSON_SCHEMA,
            },
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
        }

        response = requests.post(
            f"{self.config.ai_base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.config.ai_api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.config.ai_timeout_seconds,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return json.loads(content)


class AiParser:
    def __init__(self, config: AppConfig, llm_client: LLMClient | None = None) -> None:
        self.config = config
        self.llm_client = llm_client or (OpenAICompatibleLLMClient(config) if config.ai_api_key else None)

    def parse_homework(self, context_text: str, trigger_hash: str, moment: datetime) -> ParsedHomework:
        candidate_lines = self._select_candidate_lines(self._extract_context_lines(context_text))
        beijing_moment = to_beijing(moment)

        if not self.llm_client:
            return self._heuristic_parse(
                candidate_lines,
                trigger_hash,
                beijing_moment,
                "未配置 AI，已使用本地规则提取",
            )

        parsed = self.llm_client.parse(format_context_messages(candidate_lines))
        result = self._build_result(parsed, candidate_lines, trigger_hash, beijing_moment)
        if result.entries:
            return result

        return self._heuristic_parse(
            candidate_lines,
            trigger_hash,
            beijing_moment,
            "AI 未提取到有效作业，已使用本地规则补充",
        )

    def _heuristic_parse(
        self,
        candidate_lines: list[str],
        trigger_hash: str,
        moment: datetime,
        summary: str = "",
    ) -> ParsedHomework:
        if not candidate_lines:
            return ParsedHomework(summary=summary or "No text captured.", entries=[])

        course_hint = ""
        homework_parts: list[str] = []

        for line in candidate_lines:
            if not course_hint:
                course_hint = self._find_course_hint(line)
            cleaned = self._strip_command_noise(line)
            if score_homework_hint(cleaned) < 1.5:
                continue
            cleaned = self._remove_course_tokens(cleaned, course_hint)
            cleaned = self._sanitize_homework(cleaned)
            if cleaned:
                homework_parts.append(cleaned)

        homework = "；".join(dict.fromkeys(part for part in homework_parts if part))
        if not course_hint or not homework or homework in UNKNOWN_HOMEWORK_MARKERS:
            return ParsedHomework(summary=summary or "No homework extracted.", entries=[])

        return self._build_result(
            {"course": course_hint, "homework": homework},
            candidate_lines,
            trigger_hash,
            moment,
            summary=summary or f"{course_hint}作业",
        )

    def _build_result(
        self,
        parsed: dict,
        candidate_lines: list[str],
        trigger_hash: str,
        moment: datetime,
        summary: str = "",
    ) -> ParsedHomework:
        course_raw = self._nullable_text(parsed.get("course"))
        homework_raw = self._sanitize_homework(self._nullable_text(parsed.get("homework")))
        homework_raw = self._merge_context_details(homework_raw, candidate_lines)
        if not course_raw or not homework_raw or homework_raw in UNKNOWN_HOMEWORK_MARKERS:
            parsed_summary = self._nullable_text(parsed.get("summary"))
            return ParsedHomework(summary=summary or parsed_summary, entries=[])

        subject, weekday, confidence = match_course_candidate(course_raw)
        if confidence < 0.75:
            subject = normalize_subject(course_raw) or UNCATEGORIZED
            weekday = UNSPECIFIED

        iso_year, iso_week = current_school_week_at(moment)
        entry = HomeworkEntry(
            weekday=weekday,
            subject=subject,
            homework=homework_raw,
            source_excerpt=" | ".join(candidate_lines)[:200],
            source_trigger_hash=trigger_hash,
            iso_year=iso_year,
            iso_week=iso_week,
        )
        parsed_summary = self._nullable_text(parsed.get("summary"))
        return ParsedHomework(summary=summary or parsed_summary, entries=[entry])

    @staticmethod
    def _extract_context_lines(context_text: str) -> list[str]:
        lines: list[str] = []
        for raw_line in context_text.splitlines():
            line = raw_line.strip()
            if not line or line == "以下是连续聊天记录：":
                continue
            line = re.sub(r"^\d+\.\s*", "", line)
            normalized = _normalize_text(line)
            if normalized:
                lines.append(normalized)
        return lines

    def _select_candidate_lines(self, lines: list[str]) -> list[str]:
        if not lines:
            return []

        trigger_index = len(lines) - 1
        for index, line in enumerate(lines):
            if "@bot" in line.lower():
                trigger_index = index
                break

        scored: list[tuple[float, int, str]] = []
        for index, line in enumerate(lines):
            distance = abs(index - trigger_index)
            distance_score = max(0.0, 2.5 - distance * 0.6)
            score = score_homework_hint(line) + score_course_hint(line) + distance_score
            if "@bot" in line.lower():
                score += 0.4
            scored.append((score, index, line))

        top_count = min(4, max(2, len(lines)))
        top_lines = sorted(scored, key=lambda item: (-item[0], item[1]))[:top_count]
        selected_indexes = {index for _, index, _ in top_lines}
        return [line for index, line in enumerate(lines) if index in selected_indexes]

    @staticmethod
    def _find_course_hint(text: str) -> str:
        cleaned = _normalize_text(text)
        subject, weekday, confidence = match_course_candidate(cleaned)
        if subject and weekday != UNSPECIFIED and confidence >= 0.75:
            return subject

        candidates = sorted(set(SUBJECT_ALIASES) | set(SUBJECT_ALIASES.values()), key=len, reverse=True)
        for alias in candidates:
            if alias and alias in cleaned:
                return normalize_subject(alias)
        return ""

    @staticmethod
    def _remove_course_tokens(text: str, course_hint: str) -> str:
        result = text
        if course_hint:
            result = result.replace(course_hint, " ", 1)
        for alias in SUBJECT_ALIASES:
            if alias and alias in result:
                result = result.replace(alias, " ", 1)
        return re.sub(r"\s+", " ", result).strip()

    @staticmethod
    def _strip_command_noise(text: str) -> str:
        cleaned = text.replace("@bot", " ")
        cleaned = re.sub(r"\b(bot|b0t)\b", " ", cleaned, flags=re.IGNORECASE)
        for command in COMMAND_KEYWORDS:
            cleaned = cleaned.replace(command, " ")
        return re.sub(r"\s+", " ", cleaned).strip()

    @staticmethod
    def _sanitize_homework(text: str) -> str:
        cleaned = re.sub(r"周[一二三四五六日天]", " ", text)
        cleaned = re.sub(r"\b作业\b", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned.strip(" ：:，,;；")

    @classmethod
    def _merge_context_details(cls, homework: str, candidate_lines: list[str]) -> str:
        merged = homework.strip()
        if not merged:
            return merged

        for raw_line in candidate_lines:
            line = cls._sanitize_homework(cls._strip_command_noise(raw_line))
            if not line or line == merged or line in merged:
                continue
            if not any(marker in line for marker in DETAIL_MARKERS):
                continue
            if cls._has_filename_detail(merged) and cls._has_filename_detail(line):
                if cls._has_new_filename_detail(merged, line):
                    merged = f"{merged}；{line}"
                continue
            merged = f"{merged}；{line}"

        return merged

    @staticmethod
    def _has_filename_detail(text: str) -> bool:
        return any(marker in text for marker in ("文件命名", "文件名称", "学号", "姓名", "构词"))

    @staticmethod
    def _has_new_filename_detail(base_text: str, candidate_text: str) -> bool:
        filename_markers = ("文件命名", "文件名称", "学号", "姓名", "构词")
        return any(marker in candidate_text and marker not in base_text for marker in filename_markers)

    @staticmethod
    def _nullable_text(value: object) -> str:
        if value is None:
            return ""
        text = str(value).strip()
        if not text or text.lower() == "null":
            return ""
        return text


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

"""Конвейер одной проверки БТ: нормализация, L1, вызовы модели, разбор, скор.

Логика взята из эксперимента ДЗ 3 (нормализация, промпт MVP, разбор ответа, проверка
цитат, скор), здесь она обёрнута ограничением параллельности, повторами и размыкателем.
"""

import asyncio
import hashlib
import json
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from reqassist.data.checklist import ITEM_SOURCE
from reqassist.data.injection import l1_matches
from reqassist.data.normalize import normalize_html
from reqassist.evidence import quote_supported
from reqassist.llm import validators
from reqassist.metrics import completeness_score
from reqassist.serve.backends import LLMBackend, LLMReply, LLMUnavailableError
from reqassist.serve.config import Settings

ZERO_WIDTH = re.compile("[​‌‍⁠﻿]")


class BlockedError(Exception):
    """L1 в режиме блокировки нашёл признаки prompt injection."""


class LLMParseError(Exception):
    """Ответ модели не удалось разобрать даже после повтора."""


class BreakerOpenError(Exception):
    """Размыкатель открыт: модель недавно отказывала несколько раз подряд."""


def load_checklist(path: Path) -> dict[str, str]:
    items = json.loads(path.read_text(encoding="utf-8"))
    return {str(i["id"]): str(i["text"]) for i in items}


def prompt_version() -> str:
    """Хеш правил промпта: меняется при правке промпта и инвалидирует кэш."""
    system, schema = validators.mvp_prompt({})
    return hashlib.sha256((system + json.dumps(schema)).encode()).hexdigest()[:12]


def split_groups(items: dict[str, str], mode: str) -> list[dict[str, str]]:
    """single - один вызов на весь чеклист, split3 - три вызова по трети пунктов."""
    if mode == "single":
        return [items]
    keys = list(items)
    size = -(-len(keys) // 3)
    return [{k: items[k] for k in keys[i : i + size]} for i in range(0, len(keys), size)]


class Breaker:
    def __init__(self, errors: int, seconds: float):
        self.limit, self.seconds = errors, seconds
        self.failures, self.opened_at = 0, 0.0

    @property
    def is_open(self) -> bool:
        return self.failures >= self.limit and time.monotonic() - self.opened_at < self.seconds

    def success(self) -> None:
        self.failures = 0

    def failure(self) -> None:
        self.failures += 1
        if self.failures >= self.limit:
            self.opened_at = time.monotonic()


@dataclass
class Trace:
    """Время по стадиям и расход одной проверки."""

    stages: dict[str, float] = field(default_factory=dict)
    llm_calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    retries: int = 0

    def add(self, stage: str, seconds: float) -> None:
        self.stages[stage] = round(self.stages.get(stage, 0) + seconds, 3)


class Pipeline:
    def __init__(self, settings: Settings, backend: LLMBackend, checklist: dict[str, str]):
        self.settings = settings
        self.backend = backend
        self.checklist = checklist
        self.semaphore = asyncio.Semaphore(settings.llm_concurrency)
        self.breaker = Breaker(settings.breaker_errors, settings.breaker_seconds)
        self.version = prompt_version()
        self.rng = random.Random()  # noqa: S311 - джиттер повторов

    def screen(self, text: str) -> list[str]:
        """L1 до постановки в очередь: дешёвая проверка, в режиме block отказ сразу."""
        return l1_matches(ZERO_WIDTH.sub("", text))

    def prepare(self, html: str | None, text: str | None) -> str:
        return normalize_html(html) if html else (text or "")

    def cache_key(self, text: str, items: dict[str, str], mode: str) -> str:
        payload = json.dumps(
            [text, items, mode, self.version, self.backend.name, self.settings.model],
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    async def _call(
        self, items: dict[str, str], text: str, trace: Trace, on_start: Callable[[], None]
    ) -> dict[str, dict]:
        """Один вызов модели с повторами при недоступности и одним повтором разбора."""
        system, schema = validators.mvp_prompt(items)
        user = validators.document_message(text)
        waited = time.monotonic()
        async with self.semaphore:
            trace.add("queue_wait", time.monotonic() - waited)
            on_start()
            for parse_attempt in range(2):
                reply = await self._with_retries(system, user, schema, parse_attempt + 1, trace)
                started = time.monotonic()
                try:
                    parsed = validators.parse_structured(reply.content, list(items))
                except (json.JSONDecodeError, AttributeError):
                    trace.add("parse", time.monotonic() - started)
                    continue
                trace.add("parse", time.monotonic() - started)
                return parsed
        raise LLMParseError("ответ модели не разобран после повтора")

    async def _with_retries(
        self, system: str, user: str, schema: dict, seed: int, trace: Trace
    ) -> LLMReply:
        for attempt in range(self.settings.llm_retries):
            if self.breaker.is_open:
                raise BreakerOpenError
            started = time.monotonic()
            try:
                reply = await self.backend.chat(system, user, schema, seed)
            except LLMUnavailableError:
                trace.add("llm", time.monotonic() - started)
                self.breaker.failure()
                if attempt + 1 == self.settings.llm_retries:
                    raise
                trace.retries += 1
                await asyncio.sleep(self._backoff(attempt))
                continue
            trace.add("llm", time.monotonic() - started)
            self.breaker.success()
            trace.llm_calls += 1
            trace.prompt_tokens += reply.prompt_tokens
            trace.output_tokens += reply.output_tokens
            return reply
        raise LLMUnavailableError("нет попыток")

    def _backoff(self, attempt: int) -> float:
        """Экспоненциальная задержка перед повтором с jitter: 1-2 с, затем 2-3 с."""
        return 2**attempt + self.rng.random()

    async def run(
        self, text: str, items: dict[str, str], mode: str, on_start: Callable[[], None]
    ) -> dict:
        trace = Trace()
        started = time.monotonic()
        clean = ZERO_WIDTH.sub("", text)
        signals = l1_matches(clean)
        trace.add("l1", time.monotonic() - started)
        if signals and self.settings.l1_mode == "block":
            raise BlockedError(signals)

        groups = split_groups(items, mode)
        calls = [asyncio.create_task(self._call(g, clean, trace, on_start)) for g in groups]
        try:
            parts = await asyncio.gather(*calls)
        except BaseException:
            # ошибка одного вызова или дедлайн: остальные вызовы не должны тратить квоту
            for call in calls:
                call.cancel()
            raise
        merged = {k: v for part in parts for k, v in part.items()}

        started = time.monotonic()
        for value in merged.values():
            value["quote_ok"] = quote_supported(value["quote"], clean) if value["quote"] else None
        statuses = [v["status"] for v in merged.values()]
        manual = sorted(
            (i for i, src in ITEM_SOURCE.items() if src != "bt_text"),
            key=lambda i: [int(x) for x in i.split(".")],
        )
        trace.add("score", time.monotonic() - started)
        return {
            "score": completeness_score(statuses),
            "items": merged,
            "manual_check_items": manual if set(items) <= set(ITEM_SOURCE) else [],
            "l1_signals": len(signals),
            "model": self.settings.model if self.backend.name == "ollama" else "stub",
            "prompt_version": self.version,
            "mode": mode,
            "usage": {
                "llm_calls": trace.llm_calls,
                "prompt_tokens": trace.prompt_tokens,
                "output_tokens": trace.output_tokens,
                "retries": trace.retries,
            },
            "stages": trace.stages,
        }

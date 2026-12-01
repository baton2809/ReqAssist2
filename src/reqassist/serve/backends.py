"""Бэкенды модели: Ollama по HTTP и заглушка для нагрузочного теста."""

import asyncio
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from reqassist.serve.config import Settings


@dataclass
class LLMReply:
    content: str
    prompt_tokens: int
    output_tokens: int
    seconds: float
    done_reason: str


class LLMUnavailableError(Exception):
    """Модель недоступна или перегружена: запрос можно повторить."""


class LLMBackend(Protocol):
    name: str

    async def chat(self, system: str, user: str, schema: dict, seed: int) -> LLMReply: ...

    async def ready(self) -> bool: ...

    async def close(self) -> None: ...


class OllamaBackend:
    """Тот же запрос, что в эксперименте ДЗ 3 (reqassist.llm.ollama), но асинхронно и без кеша."""

    name = "ollama"

    def __init__(self, settings: Settings):
        self.model = settings.model
        self.num_ctx = settings.num_ctx
        self.client = httpx.AsyncClient(
            base_url=settings.ollama_url, timeout=httpx.Timeout(settings.llm_timeout, connect=5)
        )

    async def chat(self, system: str, user: str, schema: dict, seed: int) -> LLMReply:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": schema,
            "options": {
                "temperature": 0.1,
                "seed": seed,
                "num_ctx": self.num_ctx,
                "num_predict": 3000,
            },
            "keep_alive": "30m",
        }
        started = time.monotonic()
        try:
            response = await self.client.post("/api/chat", json=body)
        except httpx.TransportError as exc:
            raise LLMUnavailableError(type(exc).__name__) from exc
        # 429 и любые 5xx - отказ модели, а не ошибка запроса: повтор и размыкатель.
        # Так, например, Ollama отвечает 500 после нехватки памяти GPU, пока модель
        # не перезагрузится (найдено нагрузочным тестом, 4.9)
        if response.status_code == 429 or response.status_code >= 500:
            raise LLMUnavailableError(f"HTTP {response.status_code}")
        response.raise_for_status()
        data = response.json()
        # после сбоя памяти GPU Ollama отвечает 200 с пустым незавершённым сообщением:
        # это отказ модели, а не ответ, который не удалось разобрать
        if not data.get("done") or not data.get("message", {}).get("content"):
            raise LLMUnavailableError("пустой ответ модели")
        return LLMReply(
            content=data["message"]["content"],
            prompt_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            seconds=round(time.monotonic() - started, 2),
            done_reason=data.get("done_reason", ""),
        )

    async def ready(self) -> bool:
        try:
            response = await self.client.get("/api/tags", timeout=3)
            names = {m.get("name") for m in response.json().get("models", [])}
        except (httpx.TransportError, ValueError):
            return False
        return response.status_code == 200 and self.model in names

    async def close(self) -> None:
        await self.client.aclose()


def _lognormal(mean: float, p95: float, rng: random.Random) -> float:
    """Задержка с заданными средним и 95-м перцентилем, как у реальных вызовов MVP."""
    # mean = exp(mu + s^2/2), p95 = exp(mu + 1.645 s): s - корень квадратного уравнения
    a, b, c = 0.5, -1.645, math.log(p95) - math.log(mean)
    s = (-b - math.sqrt(b * b - 4 * a * c)) / (2 * a)
    mu = math.log(mean) - s * s / 2
    return rng.lognormvariate(mu, s)


class StubBackend:
    """Отвечает валидным JSON по схеме после задержки; разбор и скор работают как с моделью.

    Статусы детерминированы по документу и пункту, поэтому повтор даёт тот же ответ.
    """

    name = "stub"
    STATUSES = ("completed", "partial", "missing", "partial_placeholder", "not_applicable")

    def __init__(self, settings: Settings, seed: int = 0):
        self.delay = settings.stub_delay
        self.error_rate = settings.stub_error_rate
        self.rng = random.Random(seed)  # noqa: S311 - имитация задержки, не криптография

    def _sleep_seconds(self) -> float:
        if self.delay.startswith("lognormal:"):
            _, mean, p95 = self.delay.split(":")
            return _lognormal(float(mean), float(p95), self.rng)
        return float(self.delay)

    async def chat(self, system: str, user: str, schema: dict, seed: int) -> LLMReply:
        started = time.monotonic()
        await asyncio.sleep(self._sleep_seconds())
        if self.rng.random() < self.error_rate:
            raise LLMUnavailableError("stub error")
        lines = [ln.strip() for ln in user.splitlines() if len(ln.strip()) > 20]
        quote = lines[0][:150] if lines else ""
        answer = {}
        for item in schema["required"]:
            digest = hashlib.sha256(f"{user}|{item}".encode()).digest()[0]
            status = self.STATUSES[digest % 4] if quote else "missing"
            answer[item] = {
                "quote": quote if status in {"completed", "partial"} else "",
                "reason": "ответ заглушки",
                "status": status,
            }
        return LLMReply(
            content=json.dumps(answer, ensure_ascii=False),
            prompt_tokens=(len(system) + len(user)) // 4,
            output_tokens=len(schema["required"]) * 40,
            seconds=round(time.monotonic() - started, 2),
            done_reason="stop",
        )

    async def ready(self) -> bool:
        return True

    async def close(self) -> None:
        return None


def make_backend(settings: Settings) -> LLMBackend:
    if settings.backend == "stub":
        return StubBackend(settings)
    if settings.backend == "ollama":
        return OllamaBackend(settings)
    raise ValueError(f"неизвестный бэкенд: {settings.backend}")

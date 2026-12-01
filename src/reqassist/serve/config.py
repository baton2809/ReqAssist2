"""Настройки сервиса из переменных окружения с префиксом REQASSIST_."""

import os
from dataclasses import dataclass, field
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"


def _env(name: str, default: str) -> str:
    return os.environ.get(f"REQASSIST_{name}", default)


@dataclass(frozen=True)
class Settings:
    backend: str = field(default_factory=lambda: _env("BACKEND", "ollama"))  # ollama | stub
    model: str = field(default_factory=lambda: _env("MODEL", "gemma3:12b"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    # окно контекста модели: 16 тыс. токенов вмещают БТ до ~22 тыс. символов с ответом,
    # но на 16 ГБ памяти меньшее окно снижает риск нехватки памяти GPU (4.9)
    num_ctx: int = field(default_factory=lambda: int(_env("NUM_CTX", "16384")))
    # чеклист по умолчанию: JSON [{"id": ..., "text": ...}]; стандартный чеклист продукта
    # в репозиторий не входит и подключается путём к файлу
    checklist_path: Path = field(
        default_factory=lambda: Path(_env("CHECKLIST", str(EXAMPLES / "checklist_demo.json")))
    )
    # ограничения: вызовы модели идут через общий семафор, лишние задачи получают 429
    llm_concurrency: int = field(default_factory=lambda: int(_env("LLM_CONCURRENCY", "1")))
    max_queue: int = field(default_factory=lambda: int(_env("MAX_QUEUE", "20")))
    rate_limit_rpm: int = field(default_factory=lambda: int(_env("RATE_LIMIT_RPM", "100")))
    max_chars: int = field(default_factory=lambda: int(_env("MAX_CHARS", "500000")))
    # время: вызов модели, вся задача, ожидание синхронной ручки
    llm_timeout: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT", "180")))
    job_deadline: float = field(default_factory=lambda: float(_env("JOB_DEADLINE", "300")))
    sync_timeout: float = field(default_factory=lambda: float(_env("SYNC_TIMEOUT", "120")))
    llm_retries: int = field(default_factory=lambda: int(_env("LLM_RETRIES", "3")))
    # размыкатель: после N ошибок модели подряд новые задачи без кэша получают 503
    breaker_errors: int = field(default_factory=lambda: int(_env("BREAKER_ERRORS", "5")))
    breaker_seconds: float = field(default_factory=lambda: float(_env("BREAKER_SECONDS", "30")))
    cache_ttl: float = field(default_factory=lambda: float(_env("CACHE_TTL", str(24 * 3600))))
    cache_size: int = field(default_factory=lambda: int(_env("CACHE_SIZE", "1000")))
    l1_mode: str = field(default_factory=lambda: _env("L1_MODE", "monitor"))  # monitor | block
    # заглушка модели для нагрузочного теста: задержка в секундах или lognormal:<сред>:<p95>
    stub_delay: str = field(default_factory=lambda: _env("STUB_DELAY", "1"))
    stub_error_rate: float = field(default_factory=lambda: float(_env("STUB_ERROR_RATE", "0")))

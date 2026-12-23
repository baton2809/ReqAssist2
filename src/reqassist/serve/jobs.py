"""Задачи проверки: приём, ограничение очереди, дедупликация, дедлайн, хранение статусов.

Проверка длится около минуты, а ingress закрывает соединение без данных через 60 с,
поэтому клиент получает id задачи и опрашивает статус.
"""

import asyncio
import logging
import math
import time
import uuid
from dataclasses import dataclass, field

from reqassist.serve import metrics
from reqassist.serve.backends import LLMUnavailableError
from reqassist.serve.cache import TTLCache
from reqassist.serve.pipeline import BlockedError, BreakerOpenError, LLMParseError, Pipeline

ERROR_CODES = {
    BlockedError: "blocked_by_l1",
    LLMParseError: "llm_parse_error",
    LLMUnavailableError: "llm_unavailable",
    BreakerOpenError: "llm_unavailable",
    TimeoutError: "deadline_exceeded",
}


log = logging.getLogger("reqassist.serve")


class QueueFullError(Exception):
    """Задачу не принять: очередь заполнена или ожидание не уложится в дедлайн (429)."""

    def __init__(self, reason: str, retry_after: int):
        super().__init__(reason)
        self.reason, self.retry_after = reason, retry_after


@dataclass
class Job:
    job_id: str
    key: str
    status: str = "queued"  # queued | running | done | failed
    created: float = field(default_factory=time.monotonic)
    started: float | None = None
    finished: float | None = None
    result: dict | None = None
    error: str | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)

    def view(self, position: int | None) -> dict:
        body = {"job_id": self.job_id, "status": self.status}
        if self.status == "queued":
            body["queue_position"] = position
        if self.result is not None:
            body["result"] = self.result
        if self.error:
            body["error"] = self.error
        return body


class JobManager:
    def __init__(self, pipeline: Pipeline, cache: TTLCache, max_queue: int, deadline: float):
        self.pipeline, self.cache = pipeline, cache
        self.max_queue, self.deadline = max_queue, deadline
        self.ttl = cache.ttl
        # сглаженное время обработки задачи у модели; по нему оценивается ожидание в очереди
        self.service_seconds: float | None = None
        self.jobs: dict[str, Job] = {}
        self.inflight: dict[str, Job] = {}  # ключ кэша -> задача в работе
        self.tasks: set[asyncio.Task] = set()

    def active(self) -> list[Job]:
        return [j for j in self.jobs.values() if j.status in {"queued", "running"}]

    def position(self, job: Job) -> int:
        return sum(1 for j in self.active() if j.status == "queued" and j.created < job.created)

    def submit(self, text: str, items: dict[str, str], mode: str) -> tuple[Job, bool]:
        """Возвращает задачу и признак, что результат взят из кэша."""
        key = self.pipeline.cache_key(text, items, mode)
        cached = self.cache.get(key)
        if cached is not None:
            metrics.CACHE.labels("hit").inc()
            job = Job(uuid.uuid4().hex, key, "done", result=cached | {"cached": True})
            job.finished = job.created
            job.done.set()
            self._store(job)
            return job, True
        metrics.CACHE.labels("miss").inc()
        if key in self.inflight:
            return self.inflight[key], False
        if self.pipeline.breaker.is_open:
            raise BreakerOpenError
        active = len(self.active())
        if active >= self.max_queue:
            raise QueueFullError("queue_full", 30)
        wait = self.expected_wait(active, mode)
        if wait is not None and wait > self.deadline:
            # задача не успеет до дедлайна: быстрый отказ вместо 202 и ошибки через минуты
            raise QueueFullError("wait_exceeds_deadline", math.ceil(self.service_seconds or 30))
        job = Job(uuid.uuid4().hex, key)
        self._store(job)
        self.inflight[key] = job
        task = asyncio.create_task(self._run(job, text, items, mode))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return job, False

    def expected_wait(self, active: int, mode: str) -> float | None:
        """Оценка времени до конца новой задачи: волны задач перед ней x время задачи."""
        if self.service_seconds is None:
            return None
        calls = 3 if mode == "split3" else 1
        parallel = max(1, self.pipeline.settings.llm_concurrency // calls)
        return math.ceil((active + 1) / parallel) * self.service_seconds

    def _store(self, job: Job) -> None:
        self.jobs[job.job_id] = job
        # завершённые задачи живут не дольше кэша и в ограниченном числе
        now = time.monotonic()
        expired = [
            j.job_id
            for j in self.jobs.values()
            if j.finished is not None and now - j.finished > self.ttl
        ]
        for job_id in expired:
            del self.jobs[job_id]
        if len(self.jobs) > 10 * self.max_queue + 1000:
            old = [j for j in self.jobs.values() if j.status in {"done", "failed"}]
            for j in sorted(old, key=lambda j: j.created)[: len(old) // 2]:
                del self.jobs[j.job_id]

    async def _run(self, job: Job, text: str, items: dict[str, str], mode: str) -> None:
        def started() -> None:
            # в режиме split3 вызывается на каждый из трёх вызовов: статус меняется один раз
            if job.status == "queued":
                job.status = "running"
                job.started = time.monotonic()

        try:
            result = await asyncio.wait_for(
                self.pipeline.run(text, items, mode, started), self.deadline
            )
        except Exception as exc:  # любая ошибка задачи становится статусом failed
            job.status = "failed"
            job.error = next(
                (code for cls, code in ERROR_CODES.items() if isinstance(exc, cls)),
                "internal_error",
            )
            metrics.JOBS.labels("failed", job.error).inc()
            # в лог - только id задачи и код ошибки, без текста документа
            log.warning(
                '{"job_id": "%s", "event": "job_failed", "error": "%s", "exception": "%s"}',
                job.job_id,
                job.error,
                type(exc).__name__,
            )
        else:
            job.result = result | {"cached": False}
            job.status = "done"
            self.cache.put(job.key, result)
            metrics.JOBS.labels("done", "").inc()
            for stage, seconds in result["stages"].items():
                metrics.STAGE.labels(stage).observe(seconds)
            metrics.TOKENS.labels("prompt").inc(result["usage"]["prompt_tokens"])
            metrics.TOKENS.labels("output").inc(result["usage"]["output_tokens"])
            if result["l1_signals"]:
                metrics.L1.inc()
                log.warning(
                    '{"job_id": "%s", "event": "l1_signal", "patterns": %d}',
                    job.job_id,
                    result["l1_signals"],
                )
        finally:
            job.finished = time.monotonic()
            if job.status == "done" and job.started is not None:
                observed = job.finished - job.started
                self.service_seconds = (
                    observed
                    if self.service_seconds is None
                    else 0.8 * self.service_seconds + 0.2 * observed
                )
            metrics.JOB_SECONDS.labels(job.status).observe(job.finished - job.created)
            self.inflight.pop(job.key, None)
            job.done.set()

    def counts(self) -> dict[str, int]:
        active = self.active()
        return {
            "queued": sum(j.status == "queued" for j in active),
            "running": sum(j.status == "running" for j in active),
        }

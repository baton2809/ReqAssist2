"""HTTP-сервис проверки БТ по чеклисту.

Запуск: uv run --group serve uvicorn reqassist.serve.app:app --port 8000
Ручки: /health, /ready, /metrics, POST /v1/validations и GET /v1/validations/{id}
(асинхронная задача), POST /v1/validate (синхронная обёртка для проверки одним запросом).
"""

import asyncio
import json
import logging
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from reqassist.serve import metrics
from reqassist.serve.backends import make_backend
from reqassist.serve.cache import TTLCache
from reqassist.serve.config import Settings
from reqassist.serve.jobs import JobManager, QueueFullError
from reqassist.serve.pipeline import BreakerOpenError, Pipeline, load_checklist
from reqassist.serve.schemas import ValidationRequest

log = logging.getLogger("reqassist.serve")

# оценка для проверки окна контекста: около 3 символов русского текста на токен,
# системный промпт с чеклистом около 2 тыс. токенов и ответ до 3 тыс.
CHARS_PER_TOKEN = 3
PROMPT_AND_ANSWER_TOKENS = 5000

SYNC_ERROR_STATUS = {
    "blocked_by_l1": 422,
    "llm_parse_error": 502,
    "llm_unavailable": 503,
    "deadline_exceeded": 504,
    "internal_error": 500,
}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not log.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            log.addHandler(handler)
            log.setLevel(logging.INFO)
        backend = make_backend(settings)
        pipeline = Pipeline(settings, backend, load_checklist(settings.checklist_path))
        app.state.settings = settings
        app.state.pipeline = pipeline
        app.state.jobs = JobManager(
            pipeline,
            TTLCache(settings.cache_ttl, settings.cache_size),
            settings.max_queue,
            settings.job_deadline,
        )
        app.state.windows = defaultdict(lambda: [0.0, 0])  # клиент -> [начало минуты, запросов]
        yield
        await backend.close()

    app = FastAPI(title="ReqAssist: проверка БТ по чеклисту", version="0.4.0", lifespan=lifespan)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        started = time.monotonic()
        limited = _rate_limited(request)
        response = (
            JSONResponse({"error": "rate_limited"}, 429, {"Retry-After": "60"})
            if limited
            else await call_next(request)
        )
        route = (
            "rate_limited" if limited else getattr(request.scope.get("route"), "path", "unmatched")
        )
        seconds = time.monotonic() - started
        metrics.REQUESTS.labels(route, str(response.status_code)).inc()
        metrics.REQUEST_SECONDS.labels(route).observe(seconds)
        response.headers["x-request-id"] = request_id
        # в лог не попадают текст документа и цитаты: только служебные поля
        log.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "method": request.method,
                    "route": route,
                    "status": response.status_code,
                    "ms": round(seconds * 1000, 1),
                }
            )
        )
        return response

    def _rate_limited(request: Request) -> bool:
        """Лимит на приём проверок; опрос статуса и служебные ручки не ограничиваются."""
        if (
            settings.rate_limit_rpm <= 0
            or request.method != "POST"
            or not request.url.path.startswith("/v1/")
        ):
            return False
        # за ingress адрес клиента - первый в X-Forwarded-For; в продукте ключом станет
        # пользователь из токена, иначе все аналитики за одним шлюзом делят лимит
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        client = forwarded or (request.client.host if request.client else "unknown")
        window = request.app.state.windows[client]
        now = time.monotonic()
        if now - window[0] >= 60:
            window[0], window[1] = now, 0
        window[1] += 1
        return window[1] > settings.rate_limit_rpm

    async def _submit(request: Request, body: ValidationRequest):
        """Общая часть приёма задачи: ограничения размера, очереди и размыкателя."""
        if body.size() > settings.max_chars:
            metrics.REJECTED.labels("too_large").inc()
            return None, JSONResponse({"error": "document_too_large"}, 413)
        pipeline: Pipeline = request.app.state.pipeline
        items = {i.id: i.text for i in body.checklist} if body.checklist else pipeline.checklist
        # нормализация HTML - работа процессора; в отдельном потоке она не держит цикл событий
        started = time.monotonic()
        text = await asyncio.to_thread(pipeline.prepare, body.html, body.text)
        metrics.STAGE.labels("normalize").observe(time.monotonic() - started)
        # документ, который не помещается в окно модели вместе с ответом, модель молча обрежет
        if len(text) / CHARS_PER_TOKEN + PROMPT_AND_ANSWER_TOKENS > settings.num_ctx:
            metrics.REJECTED.labels("too_long_for_model").inc()
            return None, JSONResponse({"error": "document_exceeds_context"}, 413)
        if settings.l1_mode == "block" and pipeline.screen(text):
            metrics.REJECTED.labels("blocked_by_l1").inc()
            return None, JSONResponse({"error": "blocked_by_l1"}, 422)
        try:
            job, cached = request.app.state.jobs.submit(text, items, body.mode)
        except QueueFullError as exc:
            metrics.REJECTED.labels(exc.reason).inc()
            return None, JSONResponse(
                {"error": exc.reason}, 429, {"Retry-After": str(exc.retry_after)}
            )
        except BreakerOpenError:
            metrics.REJECTED.labels("breaker_open").inc()
            return None, JSONResponse(
                {"error": "llm_unavailable"},
                503,
                {"Retry-After": str(int(settings.breaker_seconds))},
            )
        return (job, cached), None

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(request: Request):
        pipeline: Pipeline = request.app.state.pipeline
        ok = await pipeline.backend.ready() and not pipeline.breaker.is_open
        body = {"status": "ready" if ok else "not_ready", "backend": pipeline.backend.name}
        return JSONResponse(body, 200 if ok else 503)

    @app.get("/metrics")
    async def prometheus(request: Request):
        for state, count in request.app.state.jobs.counts().items():
            metrics.QUEUE.labels(state).set(count)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/validations", status_code=202)
    async def create_validation(request: Request, body: ValidationRequest):
        accepted, error = await _submit(request, body)
        if error:
            return error
        job, cached = accepted
        view = job.view(request.app.state.jobs.position(job))
        return JSONResponse(view, 200 if cached else 202)

    @app.get("/v1/validations/{job_id}")
    async def get_validation(request: Request, job_id: str):
        jobs: JobManager = request.app.state.jobs
        job = jobs.jobs.get(job_id)
        if job is None:
            return JSONResponse({"error": "not_found"}, 404)
        return job.view(jobs.position(job))

    @app.post("/v1/validate")
    async def validate(request: Request, body: ValidationRequest):
        accepted, error = await _submit(request, body)
        if error:
            return error
        job, _ = accepted
        try:
            await asyncio.wait_for(job.done.wait(), settings.sync_timeout)
        except TimeoutError:
            # проверка не уложилась в ожидание: клиент продолжает опросом
            return JSONResponse(job.view(request.app.state.jobs.position(job)), 202)
        if job.status == "failed":
            return JSONResponse(job.view(None), SYNC_ERROR_STATUS.get(job.error, 500))
        return job.view(None)

    return app


app = create_app()

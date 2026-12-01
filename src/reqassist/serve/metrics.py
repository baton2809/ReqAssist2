"""Метрики Prometheus сервиса: запросы, задачи, стадии, кэш, токены, очередь."""

from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)

REQUESTS = Counter(
    "reqassist_http_requests_total", "HTTP-запросы по ручке и коду", ["route", "status"]
)
REQUEST_SECONDS = Histogram(
    "reqassist_http_request_seconds", "Время ответа ручки", ["route"], buckets=LATENCY_BUCKETS
)
JOBS = Counter("reqassist_jobs_total", "Завершённые задачи по статусу", ["status", "error"])
JOB_SECONDS = Histogram(
    "reqassist_job_seconds", "Время задачи от приёма до конца", ["status"], buckets=LATENCY_BUCKETS
)
STAGE = Histogram(
    "reqassist_stage_seconds", "Время стадии проверки", ["stage"], buckets=LATENCY_BUCKETS
)
CACHE = Counter("reqassist_cache_total", "Обращения к кэшу результатов", ["result"])
TOKENS = Counter("reqassist_llm_tokens_total", "Токены модели", ["kind"])
L1 = Counter("reqassist_l1_signals_total", "Проверки, где L1 нашёл признаки prompt injection")
QUEUE = Gauge("reqassist_jobs_active", "Задачи в работе по состоянию", ["state"])
REJECTED = Counter("reqassist_rejected_total", "Отказы в приёме задачи", ["reason"])

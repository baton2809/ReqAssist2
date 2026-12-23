"""Нагрузочный тест сервиса проверки БТ (locust).

Параметры сценария задаёт scripts/hw4_load.py через переменные окружения:
LOAD_MODE - sync (POST /v1/validate) или async (POST /v1/validations и опрос статуса);
LOAD_DOC - small, large или mix; LOAD_POOL - 0 для уникальных документов (кэш не работает)
или N для выбора из N повторяющихся документов; LOAD_STEPS - ступени "пользователи:секунды".
Для асинхронного режима сквозное время задачи пишется отдельным событием validation_e2e.
Каждый запрос пишется в LOAD_LOG (JSON Lines): по нему считаются перцентили по ступеням.
"""

import json
import os
import random
import time
import uuid
from pathlib import Path

from locust import HttpUser, LoadTestShape, between, events, task

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DOCS = {
    name: (EXAMPLES / f"bt_demo_{name}.html").read_text(encoding="utf-8")
    for name in ("small", "large")
}
MODE = os.environ.get("LOAD_MODE", "async")
DOC = os.environ.get("LOAD_DOC", "mix")
POOL = int(os.environ.get("LOAD_POOL", "0"))
POLL = float(os.environ.get("LOAD_POLL", "1"))
STEPS = [
    tuple(int(x) for x in step.split(":"))
    for step in os.environ.get("LOAD_STEPS", "1:60").split(",")
]
WAIT = [float(x) for x in os.environ.get("LOAD_WAIT", "0.5:1.5").split(":")]
LOG = os.environ.get("LOAD_LOG")
RECORDS: list[dict] = []
RUNNER = {}


@events.init.add_listener
def remember(environment, **_):
    RUNNER["env"] = environment


@events.request.add_listener
def record(request_type, name, response_time, exception, response=None, **_):
    runner = RUNNER["env"].runner
    RECORDS.append(
        {
            "t": time.time(),
            "name": name,
            "ms": round(response_time, 2),
            "status": getattr(response, "status_code", 0) if response is not None else 0,
            "ok": exception is None,
            "users": runner.user_count if runner else 0,
        }
    )


@events.quitting.add_listener
def dump(**_):
    if LOG:
        with open(LOG, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in RECORDS)


def document() -> str:
    name = DOC if DOC != "mix" else random.choice(["small", "large"])  # noqa: S311
    # уникальная отметка делает документ новым для кэша; из пула - повторяется
    tag = uuid.uuid4().hex if POOL == 0 else f"pool-{random.randrange(POOL)}"  # noqa: S311
    return DOCS[name].replace("</div>", f"<p>Версия документа {tag}</p></div>", 1)


class Analyst(HttpUser):
    wait_time = between(*WAIT)

    @task
    def validate(self) -> None:
        body = {"html": document()}
        if MODE == "sync":
            with self.client.post("/v1/validate", json=body, catch_response=True) as r:
                if r.status_code == 200:
                    r.success()
            return
        started = time.monotonic()
        with self.client.post("/v1/validations", json=body, catch_response=True) as r:
            if r.status_code not in {200, 202}:
                return
            r.success()
            job = r.json()
        while job["status"] in {"queued", "running"}:
            time.sleep(POLL)
            job = self.client.get(
                f"/v1/validations/{job['job_id']}", name="/v1/validations/{id}"
            ).json()
        events.request.fire(
            request_type="JOB",
            name="validation_e2e",
            response_time=(time.monotonic() - started) * 1000,
            response_length=0,
            exception=None if job["status"] == "done" else RuntimeError(job.get("error")),
            context={},
        )


class Steps(LoadTestShape):
    """Ступенчатый профиль: на каждой ступени фиксированное число пользователей."""

    def tick(self):
        elapsed = self.get_run_time()
        total = 0
        for users, seconds in STEPS:
            total += seconds
            if elapsed < total:
                return users, users
        return None

"""Нагрузочное тестирование сервиса проверки БТ (ДЗ 4).

Для каждого сценария поднимает сервис с нужными настройками (контейнер docker compose
с лимитами пода или локальный uvicorn), запускает locust, раз в 2-4 секунды снимает
длину очереди из /metrics и CPU и память сервиса, считает метрики по ступеням нагрузки.

Примеры:
    uv run --group serve --group load python scripts/hw4_load.py --scenario S1 S2
    uv run --group serve --group load python scripts/hw4_load.py --scenario all --target local
Сырые журналы - в data/loadtest/ (вне git), агрегаты - в reports/hw4/loadtest.json.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8000"
STUB = {"REQASSIST_BACKEND": "stub", "REQASSIST_RATE_LIMIT_RPM": "0"}

SCENARIOS = {
    "S1": {
        "title": "накладные расходы сервиса: заглушка без задержки",
        "server": STUB | {"REQASSIST_STUB_DELAY": "0", "REQASSIST_LLM_CONCURRENCY": "8",
                          "REQASSIST_MAX_QUEUE": "500"},
        "load": {"LOAD_MODE": "sync", "LOAD_DOC": "mix", "LOAD_POOL": "0", "LOAD_WAIT": "0:0",
                 "LOAD_STEPS": "1:60,5:60,10:60,20:60,40:60"},
    },
    "S2": {
        "title": "очередь: заглушка 1 с, 3 вызова модели параллельно, очередь 20",
        "server": STUB | {"REQASSIST_STUB_DELAY": "1", "REQASSIST_LLM_CONCURRENCY": "3",
                          "REQASSIST_MAX_QUEUE": "20"},
        "load": {"LOAD_MODE": "async", "LOAD_DOC": "mix", "LOAD_POOL": "0", "LOAD_POLL": "0.5",
                 "LOAD_STEPS": "1:60,3:60,6:60,12:60,30:60"},
    },
    "S3": {
        "title": "длинные проверки: задержка как у MVP (среднее 68 с, p95 108 с), пик пилота",
        "server": STUB | {"REQASSIST_STUB_DELAY": "lognormal:68:108",
                          "REQASSIST_LLM_CONCURRENCY": "3", "REQASSIST_MAX_QUEUE": "20"},
        "load": {"LOAD_MODE": "async", "LOAD_DOC": "mix", "LOAD_POOL": "0", "LOAD_POLL": "2",
                 "LOAD_WAIT": "10:30", "LOAD_STEPS": "8:480,20:240"},
    },
    "S4": {
        "title": "кэш: 10 повторяющихся документов, заглушка 5 с",
        "server": STUB | {"REQASSIST_STUB_DELAY": "5", "REQASSIST_LLM_CONCURRENCY": "3",
                          "REQASSIST_MAX_QUEUE": "50"},
        "load": {"LOAD_MODE": "async", "LOAD_DOC": "small", "LOAD_POOL": "10",
                 "LOAD_POLL": "0.5", "LOAD_STEPS": "20:180"},
    },
    "S5": {
        "title": "реальная модель gemma3:12b: сначала 1 аналитик, затем 3 одновременно",
        "server": {"REQASSIST_BACKEND": "ollama", "REQASSIST_RATE_LIMIT_RPM": "0",
                   "REQASSIST_LLM_CONCURRENCY": "1", "REQASSIST_MAX_QUEUE": "20",
                   "REQASSIST_SYNC_TIMEOUT": "600", "REQASSIST_JOB_DEADLINE": "900",
                   "REQASSIST_NUM_CTX": "8192"},
        "load": {"LOAD_MODE": "async", "LOAD_DOC": "small", "LOAD_POOL": "0", "LOAD_POLL": "2",
                 "LOAD_WAIT": "0:0", "LOAD_STEPS": "1:420,3:600"},
    },
}  # fmt: skip


def http_get(path: str, timeout: float = 3) -> str | None:
    try:
        with urllib.request.urlopen(URL + path, timeout=timeout) as r:  # noqa: S310 - localhost
            return r.read().decode()
    except OSError:
        return None


class Server:
    """Сервис под тестом: контейнер с лимитами пода или локальный процесс."""

    def __init__(self, target: str, env: dict):
        self.target, self.env = target, os.environ | env
        self.process = None
        self.container = ""

    def start(self) -> None:
        if self.target == "docker":
            cmd = ["docker", "compose", "up", "-d", "--build", "--force-recreate", "--wait"]
            subprocess.run(cmd, cwd=ROOT, env=self.env, check=True, capture_output=True)
            self.container = subprocess.run(
                ["docker", "compose", "ps", "-q", "api"], cwd=ROOT, capture_output=True, text=True
            ).stdout.strip()
        else:
            cmd = ["uvicorn", "reqassist.serve.app:app", "--port", "8000", "--no-access-log"]
            self.process = subprocess.Popen(
                cmd, cwd=ROOT, env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if (http_get("/ready") or "").startswith('{"status":"ready"'):
                return
            time.sleep(1)
        raise RuntimeError("сервис не стал готов за 2 минуты")

    def resources(self) -> dict:
        if self.target == "docker":
            out = subprocess.run(
                ["docker", "stats", "--no-stream", "--format", "{{json .}}", self.container],
                capture_output=True,
                text=True,
            ).stdout
            stats = json.loads(out or "{}")
            mem = re.match(r"([\d.]+)(\w+)", stats.get("MemUsage", "0MiB"))
            scale = {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}.get(mem.group(2), 1) if mem else 0
            return {
                "cpu_percent": float(stats.get("CPUPerc", "0%").rstrip("%") or 0),
                "mem_mib": round(float(mem.group(1)) * scale, 1) if mem else 0,
            }
        import psutil

        # один объект процесса на весь прогон: cpu_percent считает от прошлого вызова
        if not hasattr(self, "proc"):
            self.proc = psutil.Process(self.process.pid)
        return {
            "cpu_percent": self.proc.cpu_percent(interval=None),
            "mem_mib": round(self.proc.memory_info().rss / 2**20, 1),
        }

    def stop(self) -> None:
        if self.target == "docker":
            subprocess.run(["docker", "compose", "down"], cwd=ROOT, capture_output=True)
        elif self.process:
            self.process.terminate()
            self.process.wait(timeout=10)


def sample(server: Server, stop: threading.Event, out: list, started: float) -> None:
    while not stop.is_set():
        text = http_get("/metrics") or ""
        queue = {
            m.group(1): float(m.group(2))
            for m in re.finditer(r'reqassist_jobs_active\{state="(\w+)"\} ([\d.]+)', text)
        }
        out.append({"t": round(time.monotonic() - started, 1), **queue, **server.resources()})
        stop.wait(2)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, int(q * len(values)))], 1)


def summarize(records: list[dict], steps: list[tuple[int, int]], samples: list[dict]) -> list:
    """Метрики по ступеням; первые 10 секунд ступени - разгон, в расчёт не входят.

    Запрос относится к ступени по моменту отправки: для сквозного времени задачи это
    t минус длительность, иначе долгие задачи попали бы в ступень, где они закончились.
    Задачи, не завершившиеся до конца теста, в сквозное время не входят: их число -
    разница между принятыми задачами (202) и validation_e2e.
    """
    for r in records:
        r["t0"] = r["t"] - r["ms"] / 1000
    start = min(r["t0"] for r in records) if records else 0
    result, offset = [], 0
    for users, seconds in steps:
        lo, hi = start + offset + 10, start + offset + seconds
        window = [r for r in records if lo <= r["t0"] < hi]
        span = hi - lo
        names = sorted({r["name"] for r in window})
        by_name = {}
        for name in names:
            rows = [r for r in window if r["name"] == name]
            ok = [r["ms"] for r in rows if r["ok"]]
            rejected = [r["ms"] for r in rows if r["status"] == 429]
            by_name[name] = {
                "count": len(rows),
                "ok_count": len(ok),
                "rps": round(len(rows) / span, 2),
                "ok_rps": round(len(ok) / span, 2),
                "p50_ms": percentile(ok, 0.5),
                "p95_ms": percentile(ok, 0.95),
                "p99_ms": percentile(ok, 0.99),
                "error_share": round(1 - len(ok) / len(rows), 4) if rows else None,
                "status_429": len(rejected),
                "p95_429_ms": percentile(rejected, 0.95),
                "status_200": sum(r["status"] == 200 for r in rows),
                "status_202": sum(r["status"] == 202 for r in rows),
            }
        res = [s for s in samples if offset + 10 <= s["t"] < offset + seconds]
        result.append(
            {
                "users": users,
                "seconds": seconds,
                "requests": by_name,
                "queued_max": max((s.get("queued", 0) for s in res), default=None),
                "running_max": max((s.get("running", 0) for s in res), default=None),
                "cpu_percent_mean": round(sum(s["cpu_percent"] for s in res) / len(res), 1)
                if res
                else None,
                "mem_mib_max": max((s["mem_mib"] for s in res), default=None),
            }
        )
        offset += seconds
    return result


def run(name: str, target: str, quick: bool = False) -> dict:
    spec = SCENARIOS[name]
    if quick:  # короткая проверка самого скрипта: каждая ступень по 15 секунд
        steps = ",".join(f"{s.split(':')[0]}:15" for s in spec["load"]["LOAD_STEPS"].split(","))
        spec = spec | {"load": spec["load"] | {"LOAD_STEPS": steps}}
    raw = ROOT / "data/loadtest" / name
    raw.mkdir(parents=True, exist_ok=True)
    server = Server(target, spec["server"])
    print(f"{name}: {spec['title']}", flush=True)
    server.start()
    samples: list[dict] = []
    stop = threading.Event()
    started = time.monotonic()
    sampler = threading.Thread(target=sample, args=(server, stop, samples, started), daemon=True)
    sampler.start()
    env = os.environ | spec["load"] | {"LOAD_LOG": str(raw / "requests.jsonl")}
    cmd = [sys.executable, "-m", "locust", "-f", "loadtests/locustfile.py", "--headless",
           "--host", URL, "--csv", str(raw / "locust"), "--only-summary"]  # fmt: skip
    try:
        subprocess.run(cmd, cwd=ROOT, env=env, check=False, capture_output=True)
    finally:
        stop.set()
        sampler.join(timeout=5)
        server.stop()
    records = [json.loads(line) for line in (raw / "requests.jsonl").read_text().splitlines()]
    steps = [tuple(int(x) for x in s.split(":")) for s in spec["load"]["LOAD_STEPS"].split(",")]
    (raw / "samples.json").write_text(json.dumps(samples))
    return {
        "title": spec["title"],
        "target": target,
        "limits": "0.5 CPU, 1000 МиБ (docker compose)" if target == "docker" else "нет",
        "server": spec["server"],
        "load": spec["load"],
        "steps": summarize(records, steps, samples),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", nargs="+", default=["all"])
    parser.add_argument("--target", choices=["docker", "local"], default="docker")
    parser.add_argument("--quick", action="store_true", help="ступени по 15 с, без отчёта")
    parser.add_argument(
        "--from-raw", action="store_true", help="пересчитать агрегаты из data/loadtest без прогона"
    )
    args = parser.parse_args()
    names = list(SCENARIOS) if args.scenario == ["all"] else args.scenario
    out = ROOT / ("data/loadtest/quick.json" if args.quick else "reports/hw4/loadtest.json")
    report = json.loads(out.read_text()) if out.exists() else {"scenarios": {}}
    report["environment"] = {
        "host": "Apple M1 Pro, 16 ГБ; генератор нагрузки на той же машине",
        "commit": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip(),
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
    }
    if args.from_raw:
        for name in names:
            raw = ROOT / "data/loadtest" / name
            if not (raw / "requests.jsonl").exists() or name not in report["scenarios"]:
                continue
            records = [json.loads(x) for x in (raw / "requests.jsonl").read_text().splitlines()]
            samples = json.loads((raw / "samples.json").read_text())
            steps = [
                tuple(int(x) for x in s.split(":"))
                for s in report["scenarios"][name]["load"]["LOAD_STEPS"].split(",")
            ]
            report["scenarios"][name]["steps"] = summarize(records, steps, samples)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return
    for name in names:
        report["scenarios"][name] = run(name, args.target, args.quick)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{name}: готово", flush=True)


if __name__ == "__main__":
    main()

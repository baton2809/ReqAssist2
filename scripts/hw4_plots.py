"""Графики нагрузочного теста ДЗ 4 из reports/hw4/loadtest.json.

uv run --group load python scripts/hw4_plots.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/figures"


def metric(step: dict, name: str, key: str):
    return step["requests"].get(name, {}).get(key)


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.close()


def overhead(s1: dict) -> None:
    users = [s["users"] for s in s1["steps"]]
    _fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for key, label in [("p50_ms", "p50"), ("p95_ms", "p95"), ("p99_ms", "p99")]:
        ax1.plot(users, [metric(s, "/v1/validate", key) for s in s1["steps"]], "o-", label=label)
    ax1.set(xlabel="пользователей", ylabel="мс", title="S1: время ответа без модели")
    ax1.legend()
    ax2.plot(users, [metric(s, "/v1/validate", "ok_rps") for s in s1["steps"]], "o-")
    ax2.set(xlabel="пользователей", ylabel="проверок в секунду", title="S1: пропускная способность")
    ax2b = ax2.twinx()
    ax2b.plot(users, [s["cpu_percent_mean"] for s in s1["steps"]], "s--", color="tab:red")
    ax2b.set_ylabel("CPU сервиса, % ядра (лимит 50)", color="tab:red")
    ax2b.set_ylim(0, 100)
    save("hw4_overhead")


def queue(s2: dict) -> None:
    users = [s["users"] for s in s2["steps"]]
    _fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(users, [metric(s, "validation_e2e", "p50_ms") for s in s2["steps"]], "o-", label="p50")
    ax1.plot(users, [metric(s, "validation_e2e", "p95_ms") for s in s2["steps"]], "o-", label="p95")
    ax1.set(xlabel="пользователей", ylabel="мс", title="S2: сквозное время проверки")
    ax1.legend()
    accepted = [metric(s, "/v1/validations", "status_202") or 0 for s in s2["steps"]]
    rejected = [metric(s, "/v1/validations", "status_429") or 0 for s in s2["steps"]]
    ax2.bar([str(u) for u in users], accepted, label="приняты (202)")
    ax2.bar([str(u) for u in users], rejected, bottom=accepted, label="отказ (429)")
    ax2.set(xlabel="пользователей", ylabel="запросов за ступень", title="S2: приём задач")
    ax2.legend()
    save("hw4_queue")


def timeline(scenario: dict, name: str, title: str) -> None:
    samples = scenario["samples"]
    t = [s["t"] / 60 for s in samples]
    _fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(t, [s.get("queued", 0) for s in samples], label="в очереди")
    ax.plot(t, [s.get("running", 0) for s in samples], label="у модели")
    ax.set(xlabel="минуты", ylabel="задач", title=title)
    ax.legend(loc="upper left")
    axb = ax.twinx()
    axb.plot(t, [s["mem_mib"] for s in samples], color="gray", alpha=0.6, label="память")
    axb.set_ylabel("память сервиса, МиБ")
    save(name)


def main() -> None:
    report = json.loads((ROOT / "reports/hw4/loadtest.json").read_text(encoding="utf-8"))
    sc = report["scenarios"]
    if "S1" in sc:
        overhead(sc["S1"])
    if "S2" in sc:
        queue(sc["S2"])
    if "S3" in sc:
        timeline(sc["S3"], "hw4_long_jobs", "S3: очередь при проверках по ~68 с")
    if "S5" in sc:
        timeline(sc["S5"], "hw4_real_model", "S5: реальная модель gemma3:12b")


if __name__ == "__main__":
    main()

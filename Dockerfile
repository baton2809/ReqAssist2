# Сервис проверки БТ по чеклисту (ДЗ 4). Модель снаружи контейнера: Ollama на хосте
# или в отдельном контейнере, в продукте - API провайдера LLM.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --group serve --no-editable

FROM python:3.12-slim
RUN useradd --system --uid 1001 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY examples ./examples
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    REQASSIST_CHECKLIST=/app/examples/checklist_demo.json \
    REQASSIST_OLLAMA_URL=http://host.docker.internal:11434
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "reqassist.serve.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

# ДЗ №4: инференс и внедрение

## Где что лежит

| Пункт задания | Где смотреть |
| --- | --- |
| Код инференса: HTTP-сервис проверки БТ по чеклисту | [src/reqassist/serve](../src/reqassist/serve), тесты - [tests/test_serve.py](../tests/test_serve.py) |
| Запуск в контейнере | [Dockerfile](../Dockerfile), [docker-compose.yml](../docker-compose.yml) |
| Диаграмма архитектуры, компоненты и их назначение | [дизайн-документ, 4.1](ml_system_design_doc.md#41-архитектура-решения) |
| Инфраструктура | [дизайн-документ, 4.2](ml_system_design_doc.md#42-описание-инфраструктуры-и-масштабируемости) |
| Требования к быстродействию и надёжности, масштабирование | [дизайн-документ, 4.2 и 4.3](ml_system_design_doc.md#43-требования-к-работе-системы) |
| Нагрузочное тестирование и результаты | [дизайн-документ, 4.9](ml_system_design_doc.md#49-нагрузочное-тестирование), сценарии - [loadtests/locustfile.py](../loadtests/locustfile.py), прогон - [scripts/hw4_load.py](../scripts/hw4_load.py), агрегаты - [reports/hw4/loadtest.json](../reports/hw4/loadtest.json) |

## Как запустить

Нужны [uv](https://docs.astral.sh/uv/) и, для проверки на модели, [Ollama](https://ollama.com) с `gemma3:12b`. Без модели сервис работает на заглушке, которая отвечает валидным JSON с заданной задержкой.

Локально:

```bash
uv sync --group serve
REQASSIST_BACKEND=stub REQASSIST_STUB_DELAY=1 uv run --group serve uvicorn reqassist.serve.app:app --port 8000
```

В контейнере с лимитами пода (0.5 CPU, 1000 МиБ):

```bash
REQASSIST_BACKEND=stub docker compose up --build
```

Без `REQASSIST_BACKEND=stub` сервис обращается к Ollama на хосте.

Проверить, что сервис работает:

```bash
curl localhost:8000/health
curl localhost:8000/ready
python3 -c 'import json; print(json.dumps({"html": open("examples/bt_demo_small.html").read()}))' > /tmp/bt.json
curl -X POST localhost:8000/v1/validate -H 'content-type: application/json' --data @/tmp/bt.json
```

Асинхронно - поставить задачу и опросить статус:

```bash
curl -X POST localhost:8000/v1/validations -H 'content-type: application/json' --data @/tmp/bt.json
curl localhost:8000/v1/validations/<job_id>
```

Документы и чеклист в [examples/](../examples) вымышленные. Стандартный чеклист продукта в репозиторий не входит; сервис берёт чеклист из файла `REQASSIST_CHECKLIST` (JSON со списком `{"id", "text"}`) или из поля `checklist` запроса. В контейнер свой файл монтируется томом, например `docker compose run --service-ports -v ./my_checklist.json:/app/checklist.json -e REQASSIST_CHECKLIST=/app/checklist.json api`. Остальные настройки - переменные `REQASSIST_*` в [config.py](../src/reqassist/serve/config.py).

Тесты и нагрузочный тест:

```bash
uv run --group serve --group dev pytest tests
uv run --group serve --group load python scripts/hw4_load.py --scenario all
uv run --group load python scripts/hw4_plots.py
```

Агрегаты можно пересчитать из сохранённых сырых журналов без нового прогона: `scripts/hw4_load.py --scenario S1 S2 S3 S4 --from-raw`.

Полный нагрузочный прогон занимает около 45 минут и требует запущенного Docker; сценарий S5 - ещё и Ollama с `gemma3:12b`.

# Участие в проекте

## Сообщения коммитов

Используем [Conventional Commits](https://www.conventionalcommits.org/):
`<type>(<scope>): <description>`. Scope необязателен. Описание кратко
передаёт суть изменения.

- `feat` — новая возможность.
- `fix` — исправление ошибки.
- `docs` — документация.
- `refactor` — изменение структуры без изменения поведения.
- `test` — тесты.
- `build` — сборка и зависимости.
- `ci` — настройки CI.
- `chore` — остальные задачи сопровождения.

Примеры: `feat(cli): explain baseline-only plans`, `fix(runtime): handle missing CUDA`.

Для несовместимого изменения добавьте `!` после типа или scope и опишите
изменение в теле коммита через `BREAKING CHANGE:`.

## Разработка и проверки

CLI поддерживает Python 3.10+, проверки CLI выполняются на 3.10/3.12.
Для разработки по умолчанию используется Python 3.12 и uv 0.9.10.
Базовая поставка включает `huggingface-hub`; `serve` добавляет FastAPI/Uvicorn,
`quality` — PyArrow. Модельные зависимости не устанавливаются в CLI-среду:

```bash
uv sync --locked --extra serve --extra quality --extra onnx
uv run --locked --no-sync guardrail-tuner --help
uv run --locked --no-sync ruff check src
uv run --locked --no-sync ruff format --check src
uv run --locked --no-sync mypy
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:.:tests uv run --locked --no-sync pytest -p no:cacheprovider tests/test_cli.py tests/test_quality.py tests/test_new_modes.py tests/test_serving.py tests/test_serve_process.py tests/test_eval_quality_cli.py tests/test_model_env.py tests/test_standard_data.py
```

Полный набор У1 использует отдельное Python 3.13 CPU-окружение с Transformers 5.20.1,
GLiNER2 2.1.0, GLiClass 0.1.22, Laya 0.3.20, ONNX 1.20.1 и CPU ONNX Runtime 1.23.2.
Рецепт и команда находятся в job
`u1-cpu` [CI](.github/workflows/ci.yml). Не устанавливайте их поверх CLI или GPU lock.
После явной подготовки этой среды полный runner-набор запускается отдельно:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:.:tests HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO .venv-u1/bin/python -m pytest -p no:cacheprovider -q -rs tests
```

Штатные модельные профили требуют Linux/Python 3.13. CPU-фикстуры и wheel-smoke
не доказывают совместимость GPU. Изолированные SDK- и wheel-проверки описаны в CI;
они не заменяются запуском только справки из checkout.
Проверка закреплённых gated-шаблонов требует заранее заполненного HF-кеша;
без него тест явно пропускается, это не GPU-приёмка. Остальные CPU-фикстуры
не скачивают веса и не запускают платные ресурсы.

Исторические исходники У1 добавлены без массового форматирования. Проверка
ruff охватывает ядро CLI и новые integration-модули; старые результаты и approvals
не перезаписываются. Все шесть публичных команд проверяются также из wheel вне
клона и без `PYTHONPATH`; исполняемый код, пресеты и lock берутся из поставки,
не из текущего каталога. Самостоятельный `tools/benchmark.py` использует тот же
источник runner-кода, а не вручную синхронизируемую копию.

Контракт CLI v2: execution v1 и `plan --device` удалены; все старые v1-документы
отклоняются до загрузки модели. Конвертера нет — регенерируйте план:
`gt plan --config <cfg> --output plan.json`. Обе формы `plan` доступны из wheel;
`plan HF-ID` — строгая короткая форма по проверенному пресету, не metadata fallback.
При изменении пресетов сохраняйте точное сопоставление `baseline.weights.repo`,
закреплённую ревизию и отсутствие aliases/парсинга текста model card.
[Контракт, отказы и подготовка среды/данных](docs/cli-guide.md#короткая-форма-plan-по-hf-id).
Удалены `datasets`, `benchmark`, `optimize`, `tune-model`, `check-generation`,
`compare-app` и экспортированный CPU-classifier; скрытых aliases нет.
Для планов `run/serve` требуют `--variant baseline|candidate`. `eval` при отсутствии
правил автоматически измеряет baseline; технический сбой кандидата остаётся
ошибкой, не успешным fallback. Установка модельной среды допустима только с
`--setup-env` у `run/serve/eval`, без скрытого изменения существующих venv.

Для всех 16 пресетов [индексы опубликованы на Hugging Face](docs/standard_data.md).
Первый скоростной `gt eval` загружает нужный снимок и сверяет его с
[`configs/standard_data.json`](configs/standard_data.json). Проверяйте этот путь
из установленного wheel с пустым кешем. Для собственных данных через `--config`
задайте абсолютный путь и проверенную контрольную сумму манифеста.
Не публикуйте локальные наборы и не обновляйте закреплённые ревизии без согласования.
[Архив результатов](docs/results_archive.md) хранит ссылки
по SHA и контрольные суммы; исторические измерения не становятся новыми approvals.

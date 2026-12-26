# HiveTrace AutoTune Guardrails

Guardrail Tuner подбирает оптимизации для guardrail-моделей, сравнивает их
с исходной конфигурацией и запускает выбранный вариант из командной строки или по HTTP.

[Команды за минуту](docs/cli_quick_reference.md) · [Установка](docs/cli-guide.md#установка) ·
[Протокол измерений](docs/measurement_protocol_v1.md) · [Результаты RTX 5090](results/u1_handoff/2026-12-15-v6/README.md) ·
[Разработка](CONTRIBUTING.md)

[Что изменилось в v0.2.1](docs/releases/v0.2.1.md) ·
[Docker и запуск на Runpod](docs/container.md) ·
[Опубликованные сборки](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/releases)

Два навыка Codex доступны из клона репозитория и не входят в wheel:

- [`$prepare-guardrail-config`](.agents/skills/prepare-guardrail-config/SKILL.md)
  «Подготовь baseline.json для ProtectAI по пресету, только для run, без запуска».
- [`$optimize-guardrail`](.agents/skills/optimize-guardrail/SKILL.md)
  «Проверь совместимость с vLLM и покажи план оптимизаций gt без замера».

## Основной сценарий

После [установки wheel](docs/cli-guide.md#установка) доступны две равнозначные команды:
`gt` и `guardrail-tuner`. Для HTTP API установите пакет с extra `serve`.
Для [сравнения с готовым ONNX](docs/cli-guide.md#сравнение-с-готовым-onnx) начиная с v0.2.0
установите extra `onnx` и передайте `gt plan --config baseline.json --onnx model.onnx --output plan.json`.
В этом режиме CLI не подбирает правила и не рекомендует автоматически переходить на внешний граф.
Клон репозитория не нужен. Для разработки из клона выполните
`uv sync --locked --extra serve --extra quality --extra onnx` и активируйте `.venv`.

**1. Получить план.** CLI (Python 3.10+) читает метаданные без весов и GPU.
Для модели из [16 пресетов](docs/standard_data.md) укажите точный Hugging Face ID:

```bash
gt plan protectai/deberta-v3-base-prompt-injection-v2 --output plan.json
```

`plan.json` содержит исполняемый план. Вывод терминала показывает предложенные
правила, но не доказывает ускорение. Для [своей модели](docs/u1_handoff.md#своя-модель-и-нестандартный-runtime)
используйте `gt inspect` и `gt plan --config baseline.json --output plan.json`.

Для одного запроса или API можно пропустить измерение: `plan`, `run` и `serve`
работают [без скоростного корпуса](docs/cli-guide.md#запуск-без-датасета).
Например, `gt run --config plan.json --variant baseline --text "Hello" --setup-env`.
Этапы запуска видны в stderr. Если нужен предел ожидания без новых событий,
задайте `--stall-timeout` в секундах; по умолчанию CLI только предупреждает.

**2. Измерить эффект.** Для штатных моделей нужны Linux x86_64, Python 3.13
и совместимая GPU. `--setup-env` разрешает создать отдельную модельную среду
по закреплённому списку зависимостей. Первый скоростной `eval` сам скачает и
проверит [снимок данных и индексы](docs/standard_data.md).

```bash
gt eval --config plan.json --output runs/protectai --setup-env
gt report runs/protectai
```

`eval` последовательно измеряет baseline и кандидата. Если применимых правил
нет, измеряет только baseline. Для повторных сравнений можно указать
[совместимый baseline](docs/cli-guide.md#основной-путь-plan-eval-report)
через `--baseline-ref`. `report` читает каталог или ZIP офлайн.
[Качество по разметке](docs/cli-guide.md#качество) проверяется отдельно.

**3. Запустить вариант.** В `launch.command` выводится рекомендация, когда
для неё достаточно данных. Решение остаётся за пользователем: для полного плана
обязателен `--variant baseline` или `--variant candidate`. Пример для baseline:

```bash
gt run --config runs/protectai/.private/evaluated_plan.json --variant baseline --text "The meeting starts at noon."
gt serve --config runs/protectai/.private/evaluated_plan.json --variant baseline
```

[HTTP API и примеры запросов](docs/u1_handoff.md#chat-completions-api).
Храните `.private` локально: исполняемый снимок не входит в публичный ZIP.
[Переход с execution v1](docs/cli-guide.md#миграция-с-execution-v1).

## Измерения и совместимость

- ProtectAI: HF sequence classifier; AccuKnox: нативный D3 probabilities/readout, не vLLM/generate.
- [Конфиги моделей](configs/v4) задают профиль среды или собственный lock. [Шесть дополнительных моделей](docs/u1_handoff.md#шесть-новых-моделей) используют в том числе GLiClass и отдельный lock Nandi.
- Модельные бакеты и батчи задаются JSON-конфигом. Память собирается со скоростью; основные метрики p95/p50 полного батча.
- Конфиги измерителя: schema 4. Результаты v6: фиксированная сетка, до 1% смен вердиктов в каждой ячейке и отсутствие нестабильных повторов. Для совместимых полных baseline v4/v5 миграция не нужна.
- Подтверждённый OOM baseline ограничивает покрытие, а не меняет размер батча. `partial_oom` не означает успех на всей сетке. [Подключение моделей, lock и диагностика](docs/u1_handoff.md#диагностика-одной-ячейки).
- [Прерванный baseline v6](docs/u1_handoff.md#продолжение-baseline) можно продолжить с первой незавершённой ячейки. До завершения он не подходит для `--baseline-ref`.
- Исполняемый CLI-план имеет `plan_version=2`; это не версия протокола измерений.
- Guardrail Tuner применяет CUDA Graphs (`u1`) только при `batch=1` вместе с `u4`.
  В [PR #24](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/pull/24) изменили
  управление памятью. В [повторном замере на RTX 5090](results/u1_handoff/2026-12-23-release-v010.md)
  графы подготовлены во всех четырёх ячейках с прежним OOM кандидата. У PromptGuard
  B3 и B4 ускорение не прошло критерии приёмки. Большие батчи не перезапускали.
- Публичный CLI: только `inspect`, `plan`, `eval`, `report`, `run`, `serve`.
- `datasets`, `benchmark`, `optimize`, `tune-model`, `check-generation`, `compare-app`
  и экспортированный CPU-classifier удалены; скрытых aliases нет.
- Самостоятельный измеритель `tools/benchmark.py` сохранён для разработки и подготовки данных.
- Завершённые результаты v4/v5/v6 читаются офлайн; совместимые baseline переиспользуются.

## Исторические результаты

26 ноября 2026 года на RTX 5090 измерили [baseline ProtectAI и AccuKnox](results/u1_handoff/2026-11-26-new-families-baseline/README.md)
во всех 10 ячейках. В [полном eval с этими baseline](results/u1_handoff/2026-11-26-cli-eval/README.md)
ProtectAI прошёл обе ячейки. Повторный прогон AccuKnox завершился во всех восьми
ячейках, но кандидат не прошёл критерии ускорения. Смен вердиктов не было.
Эти результаты и GPU-проверка `run` и `serve` относятся к ноябрьской сборке,
а не к текущему пакету.

[Демо старого CLI (GIF)](docs/assets/cli-demo.gif) показывает execution v1.
Команды из этой записи больше не поддерживаются.

[Архив результатов: сводки, SHA256 и ссылки на оригиналы](docs/results_archive.md).
Тяжёлые артефакты истории не следует считать доступными в текущем дереве.

[Карта документов](docs/README.md) · [проверки v5](results/u1_handoff/2026-12-10-six-models/README.md) ·
[диагностика](results/u1_handoff/2026-12-13-diagnostics/README.md) ·
[HaloGuard: профилирование](results/profiling/HaloGuard1-Gen-0.8B/README.md) ·
[GLiNER: профилирование](results/profiling/GLiNER-Guard-Omni/README.md) ·
[GLiNER ONNX/compile](results/comparison/gliner/REPORT.md) ·
[T4 screening измерителя](docs/benchmark.md)

- [HiveTraceGuard-Pro: профиль на T4](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/blob/2e9d79efb091610c775b569f5a8d9dff1e706c1e/results/profiling/HiveTraceGuard-Pro/README.md).
  На длинных входах основное время GPU занимал attention в FP32 при весах в FP16.
  Измеряли генерацию одного токена на уже подготовленном входе, без токенизации.
- [Laya: vLLM и PyTorch на двух T4](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/blob/281cb91a2d9c9ce6c504c1a3a850353217749395/results/vllm-t4/LAYA-FINAL.md).
  В режиме FP32 сравнивали только вычисление решения. vLLM не показал устойчивого
  преимущества по пропускной способности перед PyTorch с группировкой по длине.
  Штатный SDK с AMP не сравнивали. В проверке вердиктов усекли 547 из 9711 входов.

Исторические исследования и approvals доступны по архивным ссылкам. Их проценты ускорения
не переносятся на новые модели, среды, данные или конфигурации.

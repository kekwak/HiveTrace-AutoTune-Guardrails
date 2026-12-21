# HiveTrace AutoTune Guardrails

Общий CLI для выбора конфигурации, измерения эффекта и запуска guardrail-моделей.

**[Запуск plan → eval → report](docs/u1_handoff.md#общий-cli-plan--eval--report)** ·
[команды за минуту](docs/cli_quick_reference.md) ·
[протокол измерений](docs/measurement_protocol_v1.md) ·
[полные конфиги моделей](configs/v4) ·
[подключение шести новых моделей](docs/u1_handoff.md#шесть-новых-моделей) ·
[результаты RTX 5090 v6](results/u1_handoff/2026-12-15-v6/README.md) ·
[история v5](results/u1_handoff/2026-12-10-six-models/README.md) ·
[повторная диагностика](results/u1_handoff/2026-12-13-diagnostics/README.md) ·
[остальные команды CLI](docs/cli-guide.md) · [разработка](CONTRIBUTING.md)

Историческое демо execution v1; прежние команды больше не поддерживаются.

![Историческая демонстрация plan и run на трёх моделях; прежний v1-сценарий больше не поддерживается](docs/assets/cli-demo.gif)

[CPU-сервинг через Docker Compose и Helm](deploy/README.md)

## Основной сценарий

Из клона репозитория, после подготовки отдельных сред и данных по инструкции:

```bash
uv run --locked --no-sync guardrail-tuner plan --config configs/v4/protectai.json --output protectai-plan.json
uv run --locked --no-sync guardrail-tuner eval --config protectai-plan.json --output runs/protectai-eval
uv run --locked --no-sync guardrail-tuner report runs/protectai-eval
```

`plan` предлагает один полный кандидат по правилам команды, без весов и GPU.
`eval` использует измеритель У1: baseline один раз, затем candidate; с
`--baseline-ref` исполняется только candidate. Confirm необязателен.
Предложение конфигурации не означает доказанное ускорение.

Короткая форма читает пресеты из коммита `HEAD`. Для локальных правок используйте `--config`:

```bash
uv run --locked --no-sync gt plan protectai/deberta-v3-base-prompt-injection-v2 --output plan.json
```

`gt` — тот же CLI. `plan <HF-ID> [--revision sha|ref] --output plan.json`
создаёт v2 только при единственном совпадении с верхнеуровневым baseline-only
пресетом `configs/v4/*.json`: точное `baseline.weights.repo`, без aliases.
По умолчанию используется закреплённая ревизия; явная ревизия обязана разрешаться
в ту же ревизию весов. Неизвестный ID, локальный каталог, несовпадение ревизии
или неоднозначность дают `needs_inference_contract`, ненулевой код и не создают
файл. Используйте `inspect` и явный `plan --config`;
[полный контракт и готовность среды/данных](docs/cli-guide.md#короткая-форма-plan-по-hf-id).

**Несовместимое изменение:** execution v1 и `plan --device` удалены. Все старые
v1-документы недопустимы до загрузки модели. Конвертера нет: создайте новый план
через `gt plan --config <cfg> --output plan.json`. Планирование не загружает веса
и не исполняет удалённый код; это не проверка готовности инференса или eval.

```bash
uv run --locked --no-sync guardrail-tuner run --config protectai-plan.json --text "The meeting starts at noon."
uv run --locked --extra serve guardrail-tuner serve --config protectai-plan.json
```

`run/serve` исполняют выбранный вариант через тот же нативный адаптер.
Нативные plan/execution v2 в `serve` предоставляют `POST /infer`, `POST /classify`,
`POST /v1/completions`,
`POST /v1/chat/completions` и `GET /v1/models` через одну загруженную модель
и общую очередь. Экспортированный `optimize` classifier v2 поддерживает только `/infer`;
[curl/SDK, поддерживаемые роли и ошибки](docs/u1_handoff.md#chat-completions-api).
`--variant baseline` выбирает исходную модель только в полном плане v2.
В отдельном `execution.json` сохранён один вариант, запускайте его без этого флага.
Разметка качества подключается
отдельно; отсутствие flips не означает сохранённое safety-качество.

## Измерения и совместимость

- ProtectAI: HF sequence classifier; AccuKnox: нативный D3 probabilities/readout, не vLLM/generate.
- Среды моделей: Linux/Python 3.13, закреплённые `team-rtx` и `team-d3`. Основной CLI не меняет их зависимости.
- Модельные бакеты и батчи задаются JSON-конфигом. Память собирается со скоростью; основные метрики p95/p50 полного батча.
- Конфиги измерителя: schema 4. Результаты v6: фиксированная сетка, до 1% смен вердиктов в каждой ячейке и отсутствие нестабильных повторов. Для совместимых полных baseline v4/v5 миграция не нужна.
- Подтверждённый OOM baseline ограничивает покрытие, а не меняет размер батча. `partial_oom` не означает успех на всей сетке. [Подключение моделей, lock и диагностика](docs/u1_handoff.md#диагностика-одной-ячейки).
- [Прерванный baseline v6](docs/u1_handoff.md#продолжение-baseline) можно продолжить с первой незавершённой ячейки. До завершения он не подходит для `--baseline-ref`.
- Новый CLI-план имеет `plan_version=2`; это не изменение версии протокола измерений.
- Старые команды `benchmark/optimize/tune-model` сохраняются, но их прежний p99-протокол не является приёмкой У1.
- `optimize` сохраняет исполняемый артефакт для `run/serve`, включая ONNX external data и контрольные суммы.
- Новые У1-команды требуют checkout. Старые самостоятельные команды остаются доступны из wheel.

[Полные baseline ProtectAI и AccuKnox](results/u1_handoff/2026-11-26-new-families-baseline/README.md):
10/10 ячеек комплектны на RTX 5090. Эти результаты не подтверждают новые правила
общего CLI. [Новый полный eval](results/u1_handoff/2026-11-26-cli-eval/README.md):
ProtectAI прошёл обе ячейки. Полный повтор AccuKnox комплектен (8/8), но кандидат
не прошёл критерии ускорения; flips нет. `run/serve` проверены на GPU для обеих
моделей. Актуальный статус интеграции указан в операционной инструкции.

## Исторические результаты

[Карта документов](docs/README.md) · [статусы проверок У1](docs/u1_handoff_readiness.md) ·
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

## Дополнительные проверки

| Команда | Назначение |
| --- | --- |
| `inspect`, `datasets` | Прочитать конфиг модели и проверить источники данных |
| `benchmark`, `optimize` | Сравнить PyTorch и ONNX Runtime для классификации |
| `tune-model`, `check-generation`, `compare-app` | Проверить компиляцию, кэш генерации или прикладные выходы |

Исторические исходники, артефакты и approvals сохраняются. Их проценты ускорения
не переносятся на новые модели, среды, данные или конфигурации.

# CLI: команды за минуту

`gt` и `guardrail-tuner` запускают один CLI. Все шесть команд доступны
[из установленного wheel](cli-guide.md#установка) без клона репозитория.

## Основные команды

| Команда | Когда использовать | Нужен GPU для штатных пресетов |
| --- | --- | --- |
| `gt inspect MODEL` | Посмотреть архитектуру и метки модели на Hugging Face или в локальном каталоге | Нет |
| `gt plan HF-ID --output plan.json` | Подобрать правила и сохранить исполняемый план v2 | Нет |
| `gt eval --config plan.json --output runs/test` | Измерить baseline и, если есть применимые правила, кандидата | Да |
| `gt report runs/test` | Пересобрать отчёт из каталога или ZIP без сети и весов | Нет |
| `gt run --config plan.json --variant baseline --text "Hello"` | Получить нативный вердикт для одного текста | Да |
| `gt serve --config plan.json --variant baseline` | Запустить HTTP-сервер на localhost:8000 (нужен extra `serve`) | Да |

## Первый запуск

```bash
gt plan protectai/deberta-v3-base-prompt-injection-v2 --output plan.json
gt eval --config plan.json --output runs/protectai --setup-env
gt report runs/protectai
```

- **План.** Передавайте в `eval` файл из `--output`, а не JSON из stdout.
  `unverified` означает, что эффект правил ещё не измерен. При
  `needs_inference_contract` проверьте модель через `gt inspect` и задайте
  [собственный конфиг](u1_handoff.md#своя-модель-и-нестандартный-runtime):
  `gt plan --config baseline.json --output plan.json`.
- **Без замера.** Для `plan`, `run` и `serve` поле `data` не требуется.
  [Пример для двух терминалов](cli-guide.md#запуск-без-датасета).
  Прогресс `run`, `serve` и `eval` идёт в stderr. `--quiet` скрывает
  обычные сообщения, `--stall-timeout 300` ограничивает паузу без событий
  пятью минутами. Таймауты сервера и модели сохраняются.
- **Среда и данные.** CLI требует Python 3.10+. Флаг `--setup-env` у `eval`,
  `run` и `serve` разрешает создать отдельную модельную среду (Linux x86_64,
  Python 3.13). Первый скоростной `eval` сам скачает и проверит
  [готовые индексы](standard_data.md) для штатного пресета. Для закрытых весов
  нужен доступ к модели.
- **Свой ONNX.** Вместо автоподбора: `gt plan --config baseline.json --onnx model.onnx --output plan.json`.
  Нужен extra `onnx`. [Контракты и ограничения](cli-guide.md#сравнение-с-готовым-onnx).
- **Повторное сравнение.** Укажите новый каталог результата и
  `--baseline-ref runs/protectai/baseline`, чтобы измерить только кандидата
  с совместимым baseline. При автоподборе без применимых правил запускается только baseline,
  а `--baseline-ref` не принимается.
- **Качество.** `--quality` добавляет отдельную парную проверку на размеченных
  данных, `--quality-only` пропускает скорость. Нужны extra `quality` и
  [поддерживаемая пара](cli-guide.md#качество).

## Что читать в report

Сначала проверьте `status` и `coverage`, затем `cells` по бакету и размеру батча.
`baseline_p95_ms` и `candidate_p95_ms` относятся ко **всему батчу**.
`p95_speedup` равен отношению baseline к candidate: 1,25× означает снижение p95 на 20%.

- `reference_pass`: пройдены проверки скорости, шума и согласованности вердиктов.
  Для engineering нужно снижение p95 строго больше 20%, для parameter больше 10%.
  В v6 допустимо до 1% смен в каждой ячейке, нестабильные повторы недопустимы.
- `partial_oom`: покрыта только часть сетки. Проверяйте исключённые ячейки.
- `quality_evaluated=false`: этот результат не подтверждает качество по разметке.

Подробности: `gt report runs/protectai --debug` и [протокол](measurement_protocol_v1.md).

## Как запустить выбранный вариант

Используйте `launch.command` из `eval` или выберите вариант явно. Пример для baseline:

```bash
gt run --config runs/protectai/.private/evaluated_plan.json --variant baseline --text "Hello"
gt serve --config runs/protectai/.private/evaluated_plan.json --variant baseline
```

Для полного плана обязателен `--variant baseline` или `--variant candidate`.
В отдельном `execution.json` v2 вариант один: флаг не нужен. Приватный снимок
не входит в ZIP. [HTTP и примеры запросов](u1_handoff.md#chat-completions-api) ·
[Миграция с v1](cli-guide.md#миграция-с-execution-v1) · [Измеритель для разработчиков](u1_handoff.md#4-baseline--поиск--подтверждение).

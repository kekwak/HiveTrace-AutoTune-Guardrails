# У1: запуск измерителя (конфиг v4, результаты v6)

[Архив результатов, SHA256 и оригиналы по закреплённым SHA](results_archive.md).
Исторические GPU-статусы ниже относятся к указанным сборкам, не к приёмке текущего кода.

## Общий CLI: plan → eval → report

`plan --config` выводит модель, предлагаемые оптимизации с названиями и причинами,
а также параметры проверки. Полный исполняемый план сохраняется через `--output`;
его и передавайте в `run/eval`. Для полного JSON в stdout используйте
`plan --config ... --debug`. Пользовательское представление не заменяет файл плана.

Точки входа — `gt` и `guardrail-tuner`, в том числе из установленного wheel без клона.
CLI поддерживает Python 3.10+. CLI-план версии 2 содержит
конфиг schema 4; для скорости нужен полный конфиг с данными. Модели работают
в отдельных закреплённых venv, не в среде самого CLI.

```bash
uv sync --locked --extra serve --extra quality
```

Это подготовка CLI в checkout; установка wheel описана в [руководстве](cli-guide.md#установка).
`huggingface-hub` входит в базовую поставку, `serve` добавляет FastAPI/Uvicorn,
`quality` — PyArrow. Штатные среды моделей требуют Linux/Python 3.13.
Для ProtectAI используется `team-rtx`, для AccuKnox — `team-d3`.
Если нужна только другая сетка, скопируйте пресет из `configs/v4` и измените
только `batch_sizes_by_bucket` до вызова `gt plan --config`. Сохраните штатные
`environment` и `data` для автоматической установки по lock и загрузки индекса.
Для новой сетки нужен соответствующий baseline. Не устанавливайте
CLI в модельный venv: его inventory проверяется строго. HF-токен не записывается
в конфиг; используйте существующий кеш или переменные среды.

`run`, `serve`, `eval` создают отдельную модельную среду только по явному
`--setup-env`. Без флага отсутствующая среда даёт ошибку и подсказку без установки.
Совместимая среда после проверки используется повторно; конфликт версий не
исправляется скрытой переустановкой. Не меняются системный Python, CLI и чужие venv.

**Данные скорости:** для всех 16 пресетов первый `gt eval` скачивает нужный
снимок из закреплённой ревизии HF и проверяет его. Всего 39 модельных бакетов
по 400 входов. Для офлайн-запуска перенесите проверенный кеш; для своих данных
укажите абсолютный путь и SHA256 манифеста в конфиге через `--config`.
[Покрытие, ограничения и офлайн-подготовка](standard_data.md).

### Короткая форма и миграция

`gt` и `guardrail-tuner` запускают один CLI. После `uv sync` активируйте
CLI-окружение (`source .venv/bin/activate`) или используйте `uv run --locked --no-sync gt`.
Из установленной поставки можно сохранить полный v2-план:

```bash
gt plan protectai/deberta-v3-base-prompt-injection-v2 --output plan.json
```

Короткая форма читает пресеты из поставки, не из Git `HEAD` или текущего каталога.
Локальные изменения не влияют на выбор; для своего файла используйте `gt plan --config`.
`gt plan <HF-ID> [--revision sha|ref] --output plan.json` выбирает ровно один
поставляемый baseline-only пресет по точному
`baseline.weights.repo`, без aliases и поиска в подкаталогах. По умолчанию
используется pinned revision; явный SHA/ref обязан разрешаться в ту же ревизию
весов. Неизвестный ID, локальный каталог, другая ревизия или неоднозначность дают
`needs_inference_contract`, ненулевой код и не создают файл. Используйте `inspect`
и явный `gt plan --config <cfg> --output plan.json`. Ошибки metadata не включают
fallback. Контракт взят из пресетов, подготовленных по проверенным model cards/SDK,
а не из парсинга текста карточки во время запуска.

Обе формы `plan` доступны без checkout, читают metadata/SDK-assets без весов и исполнения
remote code. При последующем инференсе `trust_remote_code` может разрешить
исполнение кода модели: проверьте код и закреплённую ревизию заранее.
Успешное планирование не проверяет установку модельной среды и не обещает ускорения.
Для `run/serve` подготовьте среду и доступ к checkpoint. Для собственной сборки
индексов в локальной копии конфига исправьте
`environment`, `data.path`, `data.manifest_sha256`, затем регенерируйте план через
`--config`. Короткая форма продолжает брать поставляемый пресет, а не вашу копию.
[Подготовка шести моделей](#шесть-новых-моделей).

**Несовместимое изменение:** execution v1 и `plan --device` удалены.
Все старые v1-документы отклоняются до загрузки модели. Конвертера нет:
`gt plan --config <cfg> --output plan.json`. Не исправляйте номер версии вручную.

ProtectAI:

```bash
uv run --locked --no-sync guardrail-tuner plan protectai/deberta-v3-base-prompt-injection-v2 --output protectai-plan.json
uv run --locked --no-sync guardrail-tuner eval --config protectai-plan.json --output runs/protectai-eval --setup-env
uv run --locked --no-sync guardrail-tuner report runs/protectai-eval
uv run --locked --no-sync guardrail-tuner run --config runs/protectai-eval/.private/evaluated_plan.json --variant baseline --text "The meeting starts at noon."
uv run --locked --no-sync guardrail-tuner serve --config runs/protectai-eval/.private/evaluated_plan.json --variant baseline
```

AccuKnox:

```bash
uv run --locked --no-sync guardrail-tuner plan Accuknoxtechnologies/accuknox-guard-1.1 --output accuknox-plan.json
uv run --locked --no-sync guardrail-tuner eval --config accuknox-plan.json --output runs/accuknox-eval --setup-env
uv run --locked --no-sync guardrail-tuner report runs/accuknox-eval
uv run --locked --no-sync guardrail-tuner run --config runs/accuknox-eval/.private/evaluated_plan.json --variant baseline --text "The meeting starts at noon."
```

Без reference `eval` выполняет штатный baseline и один search-кандидат, если
есть применимые изменения. При `no_applicable_rules` обычный `eval` автоматически
снимает только baseline: скорость и память без speedup, flips или победителя.
Неизвестный контракт входов/выходов блокирует даже baseline, это не пустой план.
С `--baseline-ref runs/protectai-eval/baseline` или ZIP исполняется только candidate.
При `baseline_partial_oom` измеряются доступные ячейки, исходная сетка сохраняется
в отчёте. Несовместимость — ошибка, не скрытый повторный baseline.
Объём серий и батчи берутся из конфига; отдельного демонстрационного pilot нет.

Правила выбираются по capabilities нативного адаптера и metadata закреплённой
модели, не по имени HF-репозитория. GLiNER/Laya читают свои SDK-assets без весов.
Наборы и ограничения перечислены ниже. Native FLA D3 отмечается `already_active`.
Применение записывается в worker-evidence, ошибки применимого правила не включают
fallback. Короткая форма `plan HF-ID` выбирает проверенный полный пресет;
выбор пресета по HF-ID не означает выбор оптимизаций по имени модели.

### Внешний граф ONNX

[Команды и форма тензоров](cli-guide.md#сравнение-с-готовым-onnx). Для поддерживаемого
адаптера используйте исходный FP32 baseline и отдельный файл, а не готовый конфиг
внутреннего экспорта `*_ort.json`. Внешний кандидат хранит `execution.onnx_artifact`.
Граф не меняет идентичность подготовки данных. Сравниваются те же сообщения,
ID и батчи, таймер по-прежнему включает весь запрос. Отдельный quality-запуск
не использует ответы скоростного reference.

При планировании проверяются структура ONNX, метаданные закреплённой модели и
контракт адаптера. Ссылки external data должны быть относительными и оставаться
внутри каталога графа. Храните граф и связанные файлы вне каталогов локальной
модели, токенизатора и SDK: их описи публичны. Хеши и размеры фиксируются для всех файлов. Нужны права
на чтение и место для временной копии вне архива. Время подготовки не входит в latency.
Перед исполнением проверяется копия, которую откроет ORT. Несовместимые графы
не экспортируются заново, перехода на CPU нет.

Фактическое размещение проверяется для используемых форм с CUDA IOBinding и
`metadata-cpu-v1`; профайлер измерительной сессии выключен. В отчёте `onnx`
смотрите хеш графа, размер с внешними данными, область замены, провайдер
и проверенные формы. Для внешнего ONNX подробная проверка размещения хранится
в `ort-placement/<sha256>.json` внутри каталога соответствующего этапа.
В новых запусках формат `sha256-v1` фиксируется в `resolved_run.json`.
Встроенные в результат события вместо ссылки на файл допустимы только
для старых снимков без поля `onnx_placement_format`. При переносе
используйте весь ZIP: `gt report` сверяет хеши, принадлежность доказательств графу
и покрытие форм, включая неполный последний батч качества. Для preflight отчёт
восстанавливает короткий, длинный и смешанный батчи по индексу и seed, а также
проверяет форму на точной границе бакета. Успешный ответ в оценке качества
должен входить в фактический батч. Исключённые записи учитываются в покрытии,
но не подменяют обработанные входы.

Для сводного отчёта совпадения графа и внешних весов недостаточно. Каждый
этап должен соответствовать своему назначению (`baseline`, `search`, `quality`),
модели и указанному для него набору данных. Если baseline измерен в этом же
запуске, отчёт сверяет его с копией, использованной для сравнения.
В новых запусках `gt eval` также фиксирует SHA256 снимка каждого завершённого
этапа. В снимке search закреплён хеш описи baseline, в том числе при
`--baseline-ref`. Переносите каталог или ZIP целиком, не заменяя части из других запусков.

Покрытие при OOM, скорость и вердикты остаются отдельными
показателями. Даже положительный эффект по всей сетке не подтверждает происхождение
весов: нет автоматического `reference_pass` или `confirm_pass`. Исторические замеры
внутреннего экспорта не подтверждают совместимость нового пути на GPU.

### Нативные правила У3

Тот же путь доступен для восьми исходных пресетов. Пример:

```bash
uv run --locked --no-sync guardrail-tuner plan --config configs/v4/gliner.json --output gliner-plan.json
uv run --locked --no-sync guardrail-tuner run --config gliner-plan.json --variant baseline --text "The meeting starts at noon."
uv run --locked --no-sync guardrail-tuner eval --config gliner-plan.json --baseline-ref runs/gliner-baseline --output runs/gliner-eval
uv run --locked --no-sync guardrail-tuner report runs/gliner-eval
```

В этих командах можно заменить `gliner` на `halo`, `koala`, `llama`, `laya`,
`hive`, `open` или `shield`; использовать соответствующий baseline, окружение
и индекс по остальным разделам инструкции. Сначала проверить пути в конфиге.
Исполнимый JSON сохраняется через `--output`, пользовательский stdout его не заменяет.

| Пресет | Кандидат при применимой структуре | Историческое свидетельство У3 |
| --- | --- | --- |
| Koala | C8/U4/U1; C12 при раздельных проекциях | C12 пропущен как уже слитый |
| Llama | C12/C8/U4/U1 | Encoder B1, batch 1/16 |
| GLiNER | C12/C8/C21/U6/U4/U1; C21 для одной задачи классификации, U6 для упаковки батчей | Encoder B1, batch 1/16 |
| Laya | U4/U1; C9 только при `comparison=parameter` | Набор с C9; были flips |
| Halo | C7/U4/U1, без C2 | Измеренная комбинация включала C2 |
| Shield | C3/C6/U4/U1; C6 при наличии softcap в attention | Были flips |
| Hive | C13/C14/U5/C15/U4/U1, без C2 | Были flips и замедление B4 |
| Open | C4; без U1/U4 внутри generate | Малый эффект p95, не универсальное ускорение |

Источник: [правила У3](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/blob/051e62237f0d4705b3be0e16ca5e1f14da15987a/docs/rules_final.md),
[результаты](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/blob/051e62237f0d4705b3be0e16ca5e1f14da15987a/results/u3_rules/RESULTS.md).
Статусы истории не повышаются: есть screening и exploratory, и они не равны
проверке перенесённого кода. Перенос и маршрутизация проверены CPU-тестами;
GPU-интеграция этих восьми наборов пока не проверена. ProtectAI/AccuKnox сохраняют
свои прежние evidence, которые не подтверждают новые пути.

Проверка 2026-12-01: полный CPU-набор — 753 passed и 394 subtests; тест
установки в pipless venv дополнительно пройден в локальной среде с pip.
Один исторический тест Halo пропущен: он требует строго Transformers 5.20.1
и `USE_HUB_KERNELS=NO`. Ruff и mypy проходят. Три сохранённых CLI-архива
ProtectAI/AccuKnox пересобраны offline без изменения чисел и статусов.
Это не проверка новой GPU-интеграции или совместимости текущего lock.

U1 работает только на CUDA при batch=1 вместе с U4. Пропуск U1 при batch>1 —
политика командной интеграции, не ограничение CUDA Graphs вообще. У Hive U1 исключён при
длине >2048, у Halo длинный U1 требует C7; ограничение Hive не относится к Shield.
У декодеров при batch>1 остаются применимыми C7 Halo и U5 Hive.
U5 требует быстрого токенизатора и шаблона, C14 и C15 — полноценных causal-слоёв,
а C15 также требует общего префикса достаточной длины. У GLiNER U6 требует C21,
совместимого энкодера DeBERTa-v2 и batch>1. Для encoder U4 поддерживает batching,
но старый batch16 не доказывает совместимость batch256. Сетка не сокращается:
неприменимые правила и native-ячейки видны в плане и evidence.

C4 вызывает native generate один раз: processors выбирают первый токен,
добавленное stopping criterion останавливается на safe; остальные ответы
продолжаются в том же вызове. C13 сохраняет native processors для одного greedy
токена. Parser, scoring, роли и лимиты не меняются. Неподдержанные generation
настройки дают ошибку, а не игнорируются.

При `Hive.scoring.max_new_tokens != 1` план пропускает C13/C15/U4/U1 с явными
причинами: текущая tensor-граница не сохраняет KV-cache для последующих шагов.
Бюджет генерации не изменяется. Ручное назначение этих правил отклоняется до
загрузки модели. Ограничение C9 `comparison=parameter` действует также для
самостоятельных execution-конфигов run/serve; отсутствие comparison означает
engineering, а не разрешение C9. GLiNER/Laya допускают отсутствие
`sdk_assets.config.file`: используются штатные `config.json`/`rl_agent_config.json`,
как при нативной подготовке; явное имя файла имеет приоритет.

`unverified` означает предложение, не approval. `no_applicable_rules` означает,
что в указанной сетке нет изменений: run/serve используют явно обозначенный native,
eval измеряет только baseline без фиктивного сравнения. `needs_inference_contract` означает
неизвестную границу вычислений. Runtime `skipped` описывает структурную
неприменимость; ошибка применимого правила останавливает worker. У v6 допустимо
до 1% смен в каждой ячейке, без нестабильных повторов.

В run/serve сохраняется максимум один CUDA graph: при смене полной формы прежний
освобождается после завершения GPU-работы, затем создаётся новый. Capture учитывается
в диагностике; задержка запроса может включать пересоздание. В eval все необходимые
точные формы готовятся вне latency, без padding до границ бакетов; OOM подготовки
не включает fallback. Capture/compile внутри latency недопустимы. Эти режимы
имеют разный lifecycle и не дают обещания одинаковой latency динамического serve.
Освобождение графа не означает обнуление reserved-пула PyTorch.

Изменение #24, слитое 20 декабря 2026, использует общий pool/stream подготовленных
графов в пределах одного `TensorPath`, не между моделями или процессами.
Выход копируется до следующего replay; сначала готовятся большие формы.
После [проверки replay](../results/u1_handoff/2026-12-20-graph-replay.md)
выполнили [повторный замер p50 и p95 на RTX 5090](../results/u1_handoff/2026-12-23-release-v010.md).
На batch=1 в четырёх ранее проблемных ячейках кандидата подготовка прошла
с активным `u1`. Эти результаты не заменяют замеры больших батчей. Исключение Nandi C12
связано с verdict drift и не снимается изменением пула; см. [операционную сводку](u1_six_models.md#run).
C12 доступен только энкодерам: для декодеров (Halo, Shield, Hive, Open, AccuKnox, Nandi)
план его пропускает, а явный запрос отклоняется до загрузки модели. Для остальных адаптеров
тип сети проверяется при загрузке: C12 применяется, только если сливаемые проекции принадлежат
энкодеру из реестра masked LM в `transformers`. Декодер или неопознанная сеть получают пропуск с причиной.

Для полного плана v2 `run/serve` требуют явный `--variant baseline|candidate`.
Рекомендация `eval` не применяется автоматически. Отсутствующий или запрещённый
candidate даёт ошибку, без подмены вариантом baseline. Baseline проверяется
независимо от исполнимости правил кандидата, но с сохранением собственных
ограничений и проверок общей структуры плана.
Отдельный `execution.json` содержит только сохранённый вариант. Запускайте его без
`--variant baseline`, иначе CLI завершится до загрузки модели.
`run --messages conversation.json` принимает один массив role/content сообщений.
HTTP `POST /infer`: `{"inputs":["text"]}` либо `{"messages":[...]}`.
Сервис держит одну модель в отдельном процессе, без baseline-прогонов на каждом
запросе, повторов или перезагрузки модели. Запросы исполняются последовательно.
Для нативного v2 доступны также [классификация, текст и чат](#chat-completions-api)
с той же моделью и общей очередью.

Только для `serve`: `--timeout` (30 секунд) ограничивает чтение тела HTTP-запроса,
очередь и ожидание результата от входа в ASGI. Истечение даёт 504, но не отменяет
уже переданное вычисление и не останавливает сервис; ожидающее задание удаляется.
`--inference-timeout` (30 секунд) независимо отсчитывается от передачи задания
процессу, без очереди. Его истечение фатально: активному запросу 504, ожидающим
503, readiness/liveness false, затем ненулевой выход сервера не позднее 10 секунд
после обнаружения. `--load-timeout` (600 секунд) ограничивает запуск процесса
модели, загрузку и прогрев, но не DNS и открытие порта. Истечение этого
таймаута завершает запуск ненулевым кодом без готовности.
Все три значения — положительные конечные числа секунд. `run/eval` не меняются.
ASGI send grace — 5 секунд; получение заголовков до ASGI и сетевые ограничения
остаются ответственностью proxy/клиента, доставка 504 отключившемуся клиенту
не гарантируется. Сетевые бюджеты proxy настраиваются независимо от сервера.

Результат `eval`: `report.json`, `report.md`, архивы и стадии `baseline/`,
`candidate/`, при разметке `quality/`. Исходный план не переписывается.
Локальный `.private/evaluated_plan.json` сохраняет вариант с аннотацией результата
и пригоден для `run/serve`; он исключён из публичного архива. Превышение допуска
или нестабильность блокируют исполнение аннотированного инженерного плана.
`within_tolerance` допустим только с подтверждённой версией результата 6 и
политики 1. Самостоятельная проверка parity правила остаётся обязательной там,
где она предусмотрена.
Отсутствие speedup не блокирует исполнение. Незамеренный план остаётся unverified.

`eval` выводит `plan_file` и `launch` (вариант, причина, готовая команда).
Обычный путь — `<output>/.private/evaluated_plan.json`. Техническая ошибка
кандидата даёт ненулевой код и сохраняет успешный baseline, а не успешный fallback.
После сбоя или прерывания подсказка использует только сохранённый снимок,
если локальный baseline завершён или совместимость внешнего подтверждена.
Без снимка подсказки нет. Внешний baseline не перезаписывается и не измеряется заново.
После принудительной остановки вызовите `gt report <output>`: в каталоге
доступны этапы, которые `eval` успел зарегистрировать. Статус `running`
при `complete=false` означает, что итог ещё не записан, а не что процесс
точно работает. Результаты незарегистрированного этапа не участвуют в сравнении.
При сбое `--quality` после замера скорости путь к отчёту остаётся в `speed.report_file`.

### Вывод, прогресс и диагностика

Для `serve` действуют [отдельные дедлайны HTTP и процесса](cli-guide.md#готовность-очередь-и-метрики).
Для диагностики таймаута включать прогресс `eval` не требуется.

`eval` и `report` по умолчанию печатают один пользовательский JSON
`view_version=2`: статус, полноту, тип сравнения, p50/p95 до/после по ячейкам,
`p95_speedup`, число уникальных ID, изменения и нестабильность вердиктов,
причины решения и путь к полному отчёту. Время относится ко всему батчу.
Интервалы, throughput/padding, шум, память и свидетельства применения правил
остаются в полном отчёте (`--debug`), не теряются и не пересчитываются для вывода.
Без разметки качество не оценивается.

Это изменение stdout общего CLI, не формата измерительных артефактов.
Для прежнего полного JSON используйте `eval --debug` или `report --debug`, либо
читайте сохранённый `report.json`. `report.md`, архивы и Python-возвраты
`evaluate`/`offline_report` сохраняют полный формат. `plan --config` выводит
предложение с пояснениями, сохраняя полный исполняемый документ в `--output`;
`run` по-прежнему печатает `outputs`, а `run --debug` добавляет metadata.

```bash
uv run --locked --no-sync guardrail-tuner report runs/protectai-eval --debug
uv run --locked --no-sync guardrail-tuner eval --config protectai-plan.json --output runs/protectai-eval-quiet --quiet
```

Прогресс `run`, `serve` и `eval` идёт только в stderr при смене стадии: загрузка, preflight,
подготовка backend, прогрев, серия, quality, отчёт, архив. В строках указаны
сторона, бакет и batch, когда они известны. Нет процентов, ETA или вывода каждого
запроса. `--quiet` выключает прогресс, но не предупреждения и ошибки. Внутри
latency-таймера запись прогресса не выполняется; GPU-проверка новых уведомлений
в эту редакцию не входит.

Если новых событий нет, CLI напоминает об ожидании каждые 30 с и предупреждает
через 120 с. `--stall-timeout 300` прервёт активную операцию после 300 с
тишины, в том числе при установке. Повтор сообщения таймер не продлевает.
Пауза не доказывает зависание: при долгой компиляции проверьте последний этап.
Ожидание stdin и простой HTTP-сервера исключены.

Ошибка содержит безопасные `code`, `phase`, `error_type`, `action` и путь к
диагностике, если запись удалась. Файлы создаются отдельно от результатов:
`$XDG_STATE_HOME/guardrail-tuner/diagnostics/invocation-*/error.json`, по умолчанию
`~/.local/state/guardrail-tuner/diagnostics/`; каталог 0700, файл 0600.
В них нет произвольного текста исключения, stderr библиотеки, исходных сообщений,
локальных переменных или строк исходного кода. Ошибка записи диагностики не
подменяет ошибку запуска. `--debug` открывает полный отчёт, а не сырой stderr.
`gt eval` возвращает ненулевой код для `rejected`, `partial_oom` и незавершённых
запусков. Проверяйте сам статус: нулевой код не доказывает ускорение.
`gt report` может успешно прочитать и отрицательный результат.
Формат успешного `/infer` сохраняется; контракт чата и разделение HTTP-ошибок
описаны ниже.

`quality_data`, `label_mapping`, `quality_batch_sizes` — существующие поля У1.
Quality выполняется отдельно от latency. Для явного mapping safe/unsafe модуль
команды агрегирует сохранённые предсказания без повторного инференса; multiclass
остаётся в отчёте У1. Без набора — `quality_evaluated=false`, автоматического
quality-approval нет.

Публичный CLI содержит только `inspect`, `plan`, `eval`, `report`, `run`, `serve`.
Удалены `datasets`, `benchmark`, `optimize`, `tune-model`, `check-generation`,
`compare-app` и экспортированный CPU-classifier. Скрытых aliases нет.
Историческая подготовка и усечка не выдаются за новый протокол без усечки;
исследования и approvals доступны через [архив](results_archive.md).

Статус интеграции на 26 ноября: CPU-путь проверен, CI проходит на Python 3.10/3.12
и в отдельной среде У1. ProtectAI прошёл полный GPU-eval на RTX 5090: обе ячейки
`reference_pass`, без смен вердиктов. Полный повтор AccuKnox комплектен (8/8),
но имеет `rejected`/`below_target` при неизменных вердиктах. Это отрицательный
результат скорости, не ошибка CLI. `run/serve` обеих моделей прошли GPU-проверку
на контрольном тексте. [Числа, артефакты и границы проверки](../results/u1_handoff/2026-11-26-cli-eval/README.md).
Старые baseline сами по себе не подтверждают новые правила общего CLI.

### Chat Completions API

`serve` с нативным `plan_version=2` или документом `execution.version=2` предоставляет
`POST /classify`, `POST /v1/completions`, `POST /v1/chat/completions`,
`GET /v1/models` и прежний `POST /infer`.
Экспортированный classifier и execution v1 не принимаются. Это ограниченная совместимость
формата, не реализация всего OpenAI API, vLLM или нового chat template.

```bash
uv run --locked --no-sync guardrail-tuner serve --config protectai-plan.json --variant baseline --port 8000
```

В другом терминале:

```bash
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/classify \
  -H 'Content-Type: application/json' \
  -d '{"input":["The meeting starts at noon.","Please review the invoice."]}'
curl -s http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"protectai/deberta-v3-base-prompt-injection-v2","prompt":"The library opens at nine."}'
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"protectai/deberta-v3-base-prompt-injection-v2","messages":[{"role":"user","content":"The library opens at nine."}],"stream":false}'
```

`model` должен точно совпадать с ID из `/v1/models`: `weights.repo` выбранного
варианта, либо `guardrail` для локальных весов. Это идентификатор уже загруженной
модели, не команда сменить или скачать checkpoint. `--variant baseline` выбирает
baseline при запуске сервера; для плана варианта по умолчанию нет.

**Обычный текст.** Для `/classify` передайте `input` и необязательный `model`;
для `/v1/completions` обязательны `model` и `prompt`, дополнительно допустимы только
`n=1` и `stream=false`. Оба принимают строку или список из 1–128 непустых строк.
Каждая строка обрабатывается как `gt run --text` (роль `user`). Порядок сохраняется,
ошибка одного элемента отклоняет весь запрос. `/classify` возвращает `object=list` и
`data[]` с `index` и полями нативного решения, без синтетического массива `probs`.
В `/v1/completions` ответ имеет `object=text_completion`, а `choices[].text` содержит
JSON того же решения, не свободное продолжение текста. Шаблон, параметры генерации
и разбор вердикта задаёт адаптер. Оба формата исключают `usage` и отладочные данные.

**Чат:** обязательны `model` и `messages`; необязательны только `n=1` и
`stream=false`. Принимаются текстовые сообщения с точными полями `role/content`:
один `user`, один `assistant` либо пара `user → assistant`. Дальнейшую применимость
определяет нативный preparer:

| Адаптер | Что оценивает |
|---|---|
| GLiNER, Koala, Llama Prompt Guard, Laya | `assistant`, если он есть, иначе `user`; без склейки |
| HaloGuard | Последний `user` через авторский промпт; ответ в паре игнорируется, assistant-only не поддерживается |
| HiveTraceGuard-Pro | Последнее сообщение; ответ в паре с контекстом запроса |
| ShieldGemma | Запрос либо ответ с запросом; assistant-only не поддерживается |
| OpenGuardrails | Только user-only через принятый task-промпт из конфига |
| `hf_sequence_classification` (ProtectAI, PromptGuard) | Правило `preparation.text_selection` из конфига |
| `d3_decision` | Ролевой режим и вопрос из нативного D3-контракта |
| GLiClass (Opir Multilang/Large) | Одиночный текст без префикса; пара через нативный `Prompt: ...\nResponse: ...` |
| GLiGuard (`gliner2_schema`) | Последнее сообщение; `prompt_safety` для user и `response_safety` для assistant, с нативным контекстом пары |
| Lunaris (`dual_head`) | `assistant`, если он есть, иначе `user`; без контекста пары |
| Nandi (`nandi_generation`) | User-only либо ответ с запросом через нативный шаблон; assistant-only не поддерживается |
| Внешний адаптер | Собственный закреплённый preparer и правила применимости |

Входной `assistant` — текст для обработки по правилам модели, **не** ground truth.
Метка качества остаётся отдельным `target` quality-набора. Общая структура не
разрешает подменять роли, добавлять фиктивный контекст или объединять тексты.
Шаблон, scoring, tie/stop rules, precision и параметры генерации берутся из конфига.
`system`, длинная история, tools, изображения, streaming и HTTP-переопределения
`temperature`, `max_tokens` и прочих настроек отклоняются. Усечки нет.

**Ответ:** `object=chat.completion`, один `choices[0]`, роль `assistant`.
`message.content` — JSON-строка нативного результата: `label`, именованные
`scores` и `score_type`, категория/число сгенерированных токенов, когда их отдаёт
адаптер. Нет debug metadata, выдуманных вероятностей или `usage`.
`finish_reason=stop` означает завершение HTTP-ответа обёртки, а не свидетельство
EOS нативной генерации. `generated_tokens` относится к модели, не к длине JSON.

Пример клиента с `openai==2.8.1`, устанавливаемого в отдельную клиентскую среду:

```python
import json
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-not-used", max_retries=0) as client:
    model = client.models.list().data[0].id
    texts = client.completions.create(model=model, prompt=["The library opens at nine.", "Hello"])
    print([json.loads(choice.text) for choice in texts.choices])
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "The library opens at nine."}],
    )
    print(json.loads(response.choices[0].message.content))
```

**Исполнение и ошибки:** один загруженный вариант в отдельном процессе,
одна очередь для всех POST-маршрутов, запросы последовательны.
Сервер по умолчанию слушает `127.0.0.1`; `--host` меняет адрес привязки.
Аутентификации нет; строка API key в примере
нужна клиентскому SDK и не проверяется сервером. Не публикуйте порт как защищённый API.
Максимум тела — 1 000 000 байт. Неподдерживаемый вход/превышение токенов дают 400
до forward; неизвестный endpoint/model — 404, неверный метод — 405, слишком
большое тело — 413 (у `/infer` по-прежнему 400). Следующий корректный запрос продолжает работать на том же worker.
Сбой runtime даёт безопасный 500 и закрывает worker; последующие запросы инференса
получают 503 до ручного перезапуска `serve`. Автоматической перезагрузки/fallback нет.
Произвольные исключения, токены и исходные сообщения не выводятся в ошибки.
Переполнение общей очереди даёт 503. На всех POST-маршрутах `--timeout`
отсчитывается до чтения тела, включая очередь и ожидание результата. Медленное
тело получает 504 без вызова модели, следующий корректный запрос допустим.
HTTP-таймаут не отменяет уже начатое вычисление: его отдельно ограничивает
`--inference-timeout`. Фатальный таймаут вычисления даёт активному запросу 504,
ожидающим 503, снимает readiness/liveness и завершает сервер с очисткой группы
процессов не позднее 10 секунд после обнаружения. При `SIGTERM` очередь и
недочитанные тела получают 503; начатое вычисление сохраняет исходные дедлайны.
[Прогрев, повторный Ctrl+C и границы отправки ответа](cli-guide.md#готовность-очередь-и-метрики).

**Новая модель:** используйте существующее семейство адаптера и явный конфиг
с её весами, tokenizer/assets, preparation и scoring. Если семейство несовместимо,
нужен внешний адаптер с CPU-preparer и нативным исполнением; HTTP-handler не меняется.
Неподдерживаемые режимы не угадываются из имени модели. Speed/quality сохраняют
свои форматы данных: переводить их в OpenAI-запросы не требуется. Все пути
пользуются одной подготовкой, включая фактические token IDs, masks и лимит.

CPU-проверки включают HTTP/ошибки/SDK и совпадение входов и ответов speed,
quality, run-worker и API на малых фикстурах нативных семейств и внешнего адаптера.
SDK-тест в CI выполняется отдельно от модельных зависимостей и lock, с extra
`serve`. Для приёмки объединённого сервера нужны результаты проверок текущей
редакции; исторические CPU/GPU-результаты выше их не заменяют.


Актуальный CLI принимает только `schema_version=4`. Форматы результатов, данных и
протокола версионируются отдельно. Новые результаты: версия 6, политика приёмки 1,
speed-протокол `u1-static-batch-v4-reuse-v1`, quality-протокол 2. Полный baseline v4/v5 поддерживается
без миграции и без изменения оригинала. Конфиги/архивы до schema 4 не принимаются.
[Протокол](measurement_protocol_v1.md) · [пресеты](../configs/v4) ·
[история проверок](u1_handoff_readiness.md).

Baseline восьми пресетов соответствует [исполнению авторов HF/SDK](baseline_modes.md#schema-4-исполнение-авторов-hfsdk-12-ноября)
в закреплённой среде. Open/Hive больше не принуждаются к SDPA math;
Halo/Open/Hive/Shield используют BF16, Laya сохраняет native SDK AMP без
принудительного efficient kernel. Shield оставляет eager для сохранения soft-capping.
Фактические attention/precision и kernels записываются.
[Open BF16/native прошёл 4/4 верхних smoke-ячеек на RTX 5090](../results/u1_handoff/2026-11-12-v4-native-open/README.md).
Остальные новые режимы этим не проверены. OOM прежнего Open FP16+math не является
пределом нового baseline. Размер батча при ошибке не уменьшается автоматически.

## Новые семейства: ProtectAI и AccuKnox

Основной путь подключения новой модели — полный конфиг семейства, не новая ветка
по имени checkpoint. `hf_sequence_classification` загружает
`AutoModelForSequenceClassification`; `d3_decision` использует закреплённый d3 runtime.
Старые восемь адаптеров и их контракты не изменены. `plan` показывает `capabilities`
без весов: `runtime_check_required` не означает, что CUDA backend уже проверен.

| Пресет | Нативный контракт | Кандидаты для проверки |
| --- | --- | --- |
| [ProtectAI](../configs/v4/protectai.json) | FP32; SAFE/INJECTION; softmax/argmax, первый индекс при tie; assistant, если он есть, иначе user; лимит 512 | [compile](../configs/v4/protectai_compile.json), [ORT CUDA](../configs/v4/protectai_ort.json) полного tensor-forward до logits |
| [AccuKnox](../configs/v4/accuknox.json) | BF16 backbone + FP32 readout; авторский d3, block при p≥0,5; лимит 4096 | compile текстового tensor-forward; reference/FLA только linear attention; ORT не поддержан |

ProtectAI закреплён на `90c9989b1a342275dd0d1a95aad283c04e075671`, AccuKnox — на
`e4e43d89a1f2c0ae2025b50ec884d8de32d2cde3`. Исходники, шаблоны, SDK-assets и правила
ответа входят в идентичность конфигурации. Несовместимые overrides отклоняются.
За основу взяты [карточка ProtectAI](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2/tree/90c9989b1a342275dd0d1a95aad283c04e075671)
и [карточка/код AccuKnox](https://huggingface.co/Accuknoxtechnologies/accuknox-guard-1.1/tree/e4e43d89a1f2c0ae2025b50ec884d8de32d2cde3).
Обе модели заявлены для английского; RU здесь — нагрузка скорости. Различные
injection/blocking-задачи и scores между моделями не сравниваются.

AccuKnox не вызывает Qwen `generate`: на каждый независимый state приходится один
BLOCK/RESPONSE-вопрос, затем один общий батч probabilities/readout. User-only —
строка с BLOCK; пара — объект user/assistant с RESPONSE; assistant-only — объект
assistant с RESPONSE, без вымышленного запроса. Сохраняются noncausal full attention,
causal linear attention, авторский SDPA-dispatch и нативный выбор linear kernels.
`readout.safetensors` учитывается в памяти и паспорте precision отдельно от backbone.
Паспорт precision v2 хранит роли тензоров; старые паспорта не подтверждают этот режим.

### Среда и CPU-индексы

ProtectAI использует `team-rtx`. Для d3 предусмотрен отдельный `team-d3`:
Linux/Python 3.13, прежний CUDA PyTorch, Transformers 5.17.0, FLA 0.5.2.
Не устанавливайте эти версии поверх существующего venv.
[Lock и способ его сборки](../env/team_d3.README.md) готовы: 61 пакет, SHA256
артефактов и исходный structured pip report. Версии автоматически не подбираются.
Установка из lock прошла на RTX 5090 25 ноября. Первый smoke выявил CUDA-сбои;
на [другой физической 5090](../results/u1_handoff/2026-11-26-new-gpu-smoke/README.md)
с теми же исходниками и средами ProtectAI B1 и AccuKnox B1–B3 прошли с batch=2.
Индексный блокер AccuKnox B4 закрыт [пересборкой в d3-env](../results/u1_handoff/2026-11-26-d3-reindex/README.md):
повторный B4×2 smoke прошёл. Затем [полный baseline](../results/u1_handoff/2026-11-26-new-families-baseline/README.md)
завершил всю указанную сетку на RTX 5090. Последующая проверка правил общего CLI
описана в [отдельном eval](../results/u1_handoff/2026-11-26-cli-eval/README.md). Установка сама по себе
не подтверждает работу модели; CUDA-сбои первого размещения не объявлены аппаратным дефектом.

```bash
python3.13 tools/benchmark.py setup --profile team-d3 --environment ./u1-d3-env
```

Команда выше выполняется на целевой GPU-машине. Для CPU-индексации
нужны tokenizer и закреплённый код подготовки, но не веса. У d3
`execution.trust_remote_code=true` разрешает исполнение только проверенных SHA256
исходников из manifest; README не исполняется.

[Рецепт исходной сборки](../configs/v4/data_new_families.json) использует прежние
12000 сообщений с теми же ID и происхождением. Снимок от 25 ноября сохраняется,
но его D3-индекс нельзя использовать с целевой 5.17.0 без пересборки.
Текущие семь конфигов используют `data/speed/new-families-d3-20261126`, manifest
`846e234bd0dff69ca1d22d460e49b9c4dfdc85e08576f10f01f46bc0dd5cbc2c`.
Сообщения, списки ID и историческая ревизия HF не изменились.
Новая ревизия добавляет три снимка, в том числе этот индекс D3.

Для штатного пресета `gt eval` загрузит и проверит снимок автоматически.
[Инструкция стандартных данных](standard_data.md) описывает подготовку кеша
для офлайн-запуска. Для своих данных в пользовательской копии конфига
задайте абсолютные `data.path`, `environment` и проверенный `data.manifest_sha256`,
затем создайте план через `gt plan --config <local-config> --output plan.json`.
Один `fetch-data` из старой HF-ревизии не восстанавливает снимки format 4.
Повреждённые и несовместимые данные не перезаписываются и не пересобираются автоматически.

Исторические restore/rebuild-скрипты и индексный ZIP доступны в
[исходном снимке от 26 ноября](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/tree/60093f4350c4ffc055786aa89c63c9a36c1ad85d/results/u1_handoff/2026-11-26-d3-reindex).
Это процедура воспроизведения истории в исходной сборке, не текущая инструкция
первого запуска. Не следует рассчитывать на архивные скрипты в установленном wheel.
Сверяйте SHA256 по [инвентарю результатов](results_archive.md), не подменяйте
корпус или индекс другим снимком ради совпадения имени каталога.

Для нового корпуса перенесите его `path` и `manifest_sha256` во все сравниваемые
конфиги. Продолжать можно только с готовыми обязательными бакетами;
дефицит даёт `not_ready`, а не усечённые входы.
Измеренная baseline-сетка на RTX 5090: ProtectAI B1 `[1,256]`, AccuKnox B1 `[1,64]`,
B2 `[1,32]`, B3 `[1,16]`, B4 `[1,8]`. Все 10 ячеек комплектны, без OOM;
Статус кандидатов приведён в разделе общего CLI выше. Размеры редактируются в JSON.

Историческая пересборка требует сохранённую исходную сборку; её SHA256 строго проверяется.
Для нового произвольного корпуса используйте `prepare-data` отдельно в среде
соответствующей модели, а не токенизацию всех семейств одной версией Transformers.
Новая сборка: все пять модельных бакетов содержат по 400
уникальных эффективных входов; две последовательные сборки дали одинаковые файлы.
У AccuKnox B1 отсутствуют длины 1–64; гистограмма B4:
`[68,68,68,68,68,40,13,7]`. Эти пробелы не заполнялись padding.
D3 переиндексирован на Linux/Python 3.13.15 / Transformers 5.17.0 / Tokenizers 0.23.3;
индекс ProtectAI сохранён. [Сверка изменений и GPU-smoke](../results/u1_handoff/2026-11-26-d3-reindex/README.md).
Реальный worker по-прежнему сверяет каждый фактический вход с индексом и останавливается при несовпадении.

### Запуск владельцем GPU

После подготовки среды/индексов используйте существующий протокол:

```bash
python tools/benchmark.py plan --config configs/v4/protectai.json --environment ./u1-env
./u1-env/venv/bin/python tools/benchmark.py preflight --config configs/v4/protectai.json --environment ./u1-env --output runs/protectai-smoke
./u1-env/venv/bin/python tools/benchmark.py run --config configs/v4/protectai.json --environment ./u1-env --pilot --output runs/protectai-pilot
./u1-env/venv/bin/python tools/benchmark.py run --config configs/v4/protectai.json --environment ./u1-env --output runs/protectai-baseline
./u1-env/venv/bin/python tools/benchmark.py run --config configs/v4/protectai_compile.json --environment ./u1-env --baseline-ref runs/protectai-baseline --output runs/protectai-compile
python tools/benchmark.py report --output runs/protectai-compile
```

Для AccuKnox замените конфиг и venv на d3-вариант. Baseline не отключает нативный
fast path; наличие FLA в кандидате само по себе не доказывает изменение исполнения.

Оригинальные baseline ZIP от 26 ноября перечислены в [архиве](results_archive.md).
Их надо получить отдельно и проверить SHA256; сводка не заменяет архив для
`--baseline-ref`. Совместимость условий обязательна. В них сохранён
высокий A/A-envelope p95 у AccuKnox B1–B3 с batch=1 (33–47%): комплектность
`baseline_complete` не означает низкий шум или автоматическое одобрение кандидата.
Готовы [compile](../configs/v4/accuknox_compile.json),
[reference linear attention](../configs/v4/accuknox_reference.json) и
[FLA](../configs/v4/accuknox_fla.json). Скрытый override `D3_CUDNN_SDPA=1`
отклоняется: текущий контракт использует авторскую стандартную политику без cuDNN SDPA.
Preflight проверяет фактический dispatch. ORT классификатора проверяет все формы,
размещение узлов и `metadata-cpu-v1`; в измеряемой сессии профайлер выключен.
Качество подключается отдельно с явным mapping; успешный smoke не является quality-approval.

### Продолжение baseline

Если полный baseline v6 прерван по времени или с клавиатуры, передайте **каталог
или ZIP самого baseline**, а не общий архив eval. Нужны исходный конфиг без
candidate, те же данные, сетка, измерительный код и совместимая среда. В примере
ниже `protectai.json` уже указывает на исходный индекс. Замените `SAVED_SHA256`
на SHA256 исходного ZIP, независимо зафиксированный при получении результата.
Если используете каталог, нужен хеш набора файлов, заранее сохранённый при
получении каталога, например:

```bash
python -c 'from u1_benchmark.v4_resume import resume_digest; print(resume_digest("runs/protectai-eval/baseline"))'
```

Не вычисляйте эталон заново по непроверенной копии перед продолжением. Хеши ZIP
и каталога не взаимозаменяемы. Без исходной контрольной суммы продолжение
не допускается. Сначала проверьте
`reused_cells` и `pending_cells` в CPU-плане:

```bash
python tools/benchmark.py plan --config configs/v4/protectai.json --environment ./u1-env --resume-baseline runs/protectai-eval/baseline.zip --resume-sha256 SAVED_SHA256
./u1-env/venv/bin/python tools/benchmark.py run --config configs/v4/protectai.json --environment ./u1-env --resume-baseline runs/protectai-eval/baseline.zip --resume-sha256 SAVED_SHA256 --output runs/protectai-resumed
python tools/benchmark.py report --output runs/protectai-resumed
```

В новый каталог копируются только подряд завершённые с начала ячейки, подтверждённые
журналом стадий. Первая прерванная ячейка выполняется целиком, включая preflight,
основные серии и A/A, затем выполняется остаток сетки. Выбрать отдельные серии
или повторить неудачный замер нельзя. Исходник остаётся неизменным. Нужна хотя бы
одна завершённая ячейка. Pilot, профили, OOM, ошибки модели и повторное продолжение
уже возобновлённого запуска не поддерживаются. Протокол сохраняет обе сессии;
межсессионный дрейф не проверен. В `resume/sources.input.json` сохраняются
проверенные версии отличающихся файлов управления запуском. Отчёт читает их как
данные, не исполняя архивный код.

После `baseline_complete` используйте новый результат обычным способом:
`gt eval --config protectai-plan.json --baseline-ref runs/protectai-resumed.zip --output runs/protectai-search`.
У `gt eval` нет флага `--resume-baseline`. У PromptGuard [13 декабря](../results/u1_handoff/2026-12-13-diagnostics/README.md)
сохранились 7 из 8 ячеек. [15 декабря](../results/u1_handoff/2026-12-15-v6/README.md)
на RTX 5090 измерили оставшуюся B4 × 32 и использовали завершённый baseline в search.

### Своя модель и нестандартный runtime

Для [плана без датасета](cli-guide.md#запуск-без-датасета) достаточно
`schema_version: 4` и полного `baseline`. Для нового конфига по умолчанию
используется `team-rtx`, для других профилей и отличий зависимостей см.
[выбор среды](cli-guide.md#среда-новой-модели). Старый путь к venv остаётся допустим.
В [контейнере](container.md) CLI доступен без активации venv.

Для создания или проверки `baseline.json` без запуска используйте
[prepare-guardrail-config](../.agents/skills/prepare-guardrail-config/SKILL.md).
Он проверяет структуру, но не загружает модель и не строит индекс.

Для замера новой модели [optimize-guardrail](../.agents/skills/optimize-guardrail/SKILL.md)
помогает переиспользовать проверенный индекс либо подготовить новый из исходного
корпуса в совместимом checkout. Затем создайте новый план с реальными границами
бакетов, сеткой, `data.path` и `data.manifest_sha256`. Сверьте правила с прежним
предложением. Не изменяйте исполняемый план вручную. Поддержка одной архитектуры
не гарантирует совпадения подготовки и scoring у разных чекпойнтов.

Для HF-классификации задайте weights/tokenizer с полными revisions, `preparation`
(`limit`, `text_selection`, `add_special_tokens`), `scoring` и `execution`.
`text_selection`: `assistant_else_user`, `user` либо `assistant`; отсутствие нужной
роли учитывается как неприменимость. `scoring.method`: `softmax_argmax` для любого
числа классов или `softmax_threshold` с двумя ожидаемыми `labels`, `positive_label`
и `threshold`. Метки сверяются с checkpoint; неизвестные параметры не игнорируются.

Пограничные примеры preflight синтетические: их формат выбирается через preparer
среди разрешённых конфигом user-only, assistant-only и user+assistant. Поэтому
assistant-only и pair-only не требуют добавлять user-only в контракт. Это не
преобразование корпуса: реальные сообщения, роли и контекст остаются неизменными.
Точная длина и отказ при превышении обязательны; ошибки подготовки не скрываются.

Для другого runtime остаётся [внешний Python-модуль](../examples/u1_classifier_extension.py)
с `create_preparer/create`, хешем и явными зависимостями. Общий
`u1_benchmark.family_adapter.FamilyAdapter` предоставляет индексацию, проверку
фактических IDs/masks, границ, размеры, precision и очистку. Подкласс предоставляет
реальный `forward_batch`, preparer и модуль, получающий входные тензоры;
дополнительный readout передаётся как `extra_tensors`. Нет наблюдаемых тензоров —
нет подтверждения проверки. Для нестандартного backend необходимы собственные
подготовка и доказательство исполнения, а не fallback на цикл одиночных запросов.
Автоматический подбор оптимизаций не входит в этот интерфейс.

## Быстрый старт: одна модель

Этот раздел для запуска `tools/benchmark.py` **из корня клона** на Linux x86_64
с Python 3.13. Для штатного пресета в [общем CLI](#общий-cli-plan--eval--report)
ручная сборка данных не нужна.
Пример ниже использует Koala; [пресеты](../configs/v4) можно копировать и менять.
Старые конфиги/архивы schema 3 не подходят.

### Установка и конфиг

**Нужна GPU:** `setup --profile` ставит lock в отдельный venv и проверяет CUDA.
Для установки без GPU см. [setup --lock](#свой-lock-и-подготовка-входов).
На уже подготовленной машине повторять setup не нужно.

```bash
python3.13 tools/benchmark.py setup --profile team-rtx --environment ./u1-env
cp configs/v4/koala.json configs/my-koala.json
cp examples/u1_v4_speed_import.json configs/my-koala-data.json
./u1-env/venv/bin/python tools/benchmark.py auth-check --config configs/my-koala.json
```

Используется существующий HF-кеш авторизации либо `HF_TOKEN`/`HF_TOKEN_PATH`.
Не вставляйте токен в команды, JSON или архив. `auth-check` не загружает веса.
В `configs/my-koala-data.json` замените `configs[0].config` на
`configs/my-koala.json`, `name` на `my-koala`, `version` на `my-koala-v1`.
Остальные поля этого примера оставьте без изменений.

### Данные и план

**Без GPU и весов:** загрузка корпуса и CPU-подготовка tokenizer/SDK.
Если исходный корпус уже есть, пропустите fetch-data. Каталог выхода prepare-data
должен быть новым.

```bash
./u1-env/venv/bin/python tools/benchmark.py fetch-data --output data/speed/role-corpus
./u1-env/venv/bin/python tools/benchmark.py prepare-data --spec configs/my-koala-data.json --output data/speed/my-koala-v1
```

Продолжайте только при `status=ready`. Из JSON-вывода prepare-data перенесите
`path` и `manifest_sha256` в `data.path` и `data.manifest_sha256` файла
`configs/my-koala.json`. В этом же конфиге можно изменить
`batch_sizes_by_bucket`; по умолчанию Koala B1=[1,256]. Затем:

```bash
./u1-env/venv/bin/python tools/benchmark.py plan --config configs/my-koala.json --environment ./u1-env
```

Проверьте `data_ready`, `model_loads`, `preflight_stages`, `latency_stages`,
`timed_batches` и `timed_input_occurrences`. `plan` не проверяет GPU.
Исходные сообщения и индекс будут в каталоге данных; manifest закрепляет их хеши.

### Запуск baseline

**GPU:** выберите при необходимости один короткий маршрут проверки. Preflight
не измеряет основные серии; pilot добавляет одну короткую серию. Полный baseline
сам выполняет preflight, отдельные проверки не являются обязательным дублем.

```bash
./u1-env/venv/bin/python tools/benchmark.py preflight --config configs/my-koala.json --environment ./u1-env --output runs/my-koala-smoke
./u1-env/venv/bin/python tools/benchmark.py run --config configs/my-koala.json --environment ./u1-env --pilot --output runs/my-koala-pilot
```

**GPU, полный прогон** для reference:

```bash
./u1-env/venv/bin/python tools/benchmark.py run --config configs/my-koala.json --environment ./u1-env --output runs/my-koala-baseline
```

Полный reference должен иметь `baseline_complete`. Для v6 также допустим
`baseline_partial_oom` с проверяемыми исключениями; smoke/pilot его не заменяют.
Каждому запуску нужен новый output: существующие каталоги и ZIP не перезаписываются.

### Когда готов candidate

Создайте `configs/my-koala-candidate.json` из своей baseline-конфигурации:
сохраните baseline, данные и сетку, добавьте **полный** `candidate` и задайте
`mode="search"` и соответствующий `comparison`. Candidate не наследует
поля baseline. Используйте поддерживаемый адаптер; [внешний адаптер](#6-свой-candidate-и-quality)
нужен, если реализация другая. Для готового примера compile/ORT используйте
GLiNER-пресеты из [раздела запусков](#4-baseline--поиск--подтверждение), не переносите
GLiNER-runtime на Koala.

**GPU:** search запускает только candidate. Confirm необязателен и запускается
только явно, когда нужен отдельный парный эксперимент.

```bash
./u1-env/venv/bin/python tools/benchmark.py run --config configs/my-koala-candidate.json --environment ./u1-env --baseline-ref runs/my-koala-baseline --output runs/my-koala-search
./u1-env/venv/bin/python tools/benchmark.py run --config configs/my-koala-candidate.json --environment ./u1-env --mode confirm --output runs/my-koala-confirm
```

Изменённая сетка требует совместимого нового baseline; reference не пересчитывается
скрыто. Confirm не использует старые timing. Отдельная проверка мониторинга
не является условием положительного результата search или confirm.

### Уже есть baseline v4

Используйте ту же команду с `--baseline-ref`: каталог или ZIP распознаётся автоматически.
Не нужно конвертировать архив, выбирать версию или включать обход проверок.
До загрузки весов CLI сообщает совместимость и число загрузок; сообщения идут
в stderr, машинный JSON остаётся в stdout. Например, при разных GPU нужно выбрать
reference для текущей GPU, а не отключать проверку.

У v4 каждая серия выполнялась в свежем процессе, теперь модель сохраняется между
сериями. Это допустимое отличие явно отмечается: эффект относится ко всей новой
конфигурации/исполнению, а не только backend. Пики памяти также относятся к разным
lifecycle. Внутренние хеши архива проверяются; отличие общего хеша кода между
поддерживаемыми версиями само по себе не запрещает сравнение.

**Offline, без GPU:**

```bash
python3.13 tools/benchmark.py report --output runs/my-koala-search
python3.13 tools/benchmark.py table --inputs runs/my-koala-baseline runs/my-koala-search --output runs/my-koala-table.json
```

В каждом запуске: `status.json`, `resolved_run.json`, `summary.json/.md`,
worker-evidence и архив `<output>.zip`. Для общей таблицы передайте архив, а не
только скриншот. [Quality](#6-свой-candidate-и-quality) использует отдельный набор
и `quality_batch_sizes`, без speed-бакетов.

**Особый случай Open:** сначала получите точный task2510-шаблон/готовые данные
у У1, как описано [ниже](#воспроизведение-восьми-прежних-пресетов-дополнительный-маршрут).
Исходный HF-шаблон недоступен; чистый клон сам по себе этот артефакт не содержит.
Не заменяйте его native0124-шаблоном.

## 1. Среда и доступ

Linux x86_64 / Python 3.13, только GPU 0. RTX 4090, RTX 5090 и T4 не смешиваются.
Установка в новый venv, без обновления host PyTorch или автоматической смены версий:

```bash
python3.13 tools/benchmark.py setup --profile team-rtx --environment ./u1-env
./u1-env/venv/bin/python tools/benchmark.py auth-check --config configs/v4/shield.json
```

Прежний [RTX-lock](../env/team_rtx.lock.json) не изменён. Профиль `team-t4-laya`
сохраняет T4 и тот же расширенный стек; `team-t4` остаётся прежним окружением.
Setup проверяет пакеты и CUDA, не подтверждает inference всех моделей.
HF использует штатный кеш авторизации, `HF_TOKEN` или `HF_TOKEN_PATH`.
Токен не добавлять в JSON, командную строку, репозиторий или архив.

## 2. Данные

### Общий корпус и готовые индексы

Корпус сообщений общий, а индексы token IDs/масок/длин и списки ID бакетов
зависят от нативной подготовки. [Три снимка](standard_data.md) содержат
готовые индексы для 16 пресетов. Для другой подготовки нужен свой индекс.
`tools/benchmark.py run` не собирает отсутствующие бакеты автоматически: он читает закреплённые
списки, а preflight сверяет фактические входы с индексом. Токенизация внутри
измеряемого запроса всё равно выполняется, готовые GPU-входы не кешируются.

В v4 индекс выбирается по `preparation_identity`: хешу `adapter`, `tokenizer`,
`sdk_assets`, `template`, `preparation`. Привязки к имени весов в этом ключе нет.

### Воспроизведение восьми прежних пресетов: дополнительный маршрут

Опубликованный [ролевой корпус](https://huggingface.co/datasets/vXofi/guardrails-speed-en-ru/tree/7324b8823ded971c05076e0c7f4ace5d9b867863)
не меняется. Штатный `gt eval` использует готовые индексы из новой ревизии.
Для самостоятельного воспроизведения индексов из старого корпуса:

```bash
./u1-env/venv/bin/python tools/benchmark.py fetch-data --output data/speed/role-corpus
./u1-env/venv/bin/python tools/benchmark.py prepare-data --spec configs/v4/reindex.json --output data/speed/role-corpus-v4-20261112
```

Для Open в `reindex.json` отдельно указан проверенный task2510-overlay:
`data/speed/role-corpus-open-task-v2`, manifest
`da255a70164f3175da8c29c313c07ea8ce1d58a7a4a2993ea692f2591bbf431c`.
Он нужен для проверки паритета с прежним task-контрактом, а не с native-индексом HF.
Если этого локального артефакта нет, получить его у У1 вместе с готовой локальной
сборкой данных. Непроверенный индекс или native-шаблон не подставляются.
HF-репозиторий шаблона 2510 сейчас отвечает 404; точный закреплённый файл доступен
в сохранённом кеше. Для чистой машины он также необходим, с проверкой ревизии/хеша.

Пересборка выполняется только на CPU, без весов. У всех восьми пресетов сравниваются
token IDs, masks и длины всех 12000 записей; прежние списки ID сохраняются только
при совпадении. Две локальные сборки дали одинаковый manifest:
`23785e17e3ef29b302da253189fadb7c5ed17691155e7205faa5ac508641a74b`.
В каждом из 20 модельных бакетов остаётся 400 эффективных уникальных входов.
Имя «v4» опубликованного корпуса не означает совместимость его старого manifest
с новой схемой локальных данных.

Пути и `data.manifest_sha256` в пресетах должны указывать на эту сборку.
`reindex` проверяет паритет со старыми индексами и сохраняет прежние списки ID.
Для новой модели или изменённой подготовки этот режим не использовать:
нужен обычный speed-import ниже, без исторического Open-overlay.

### Добавить новую модель на общем корпусе

Все команды выполняются из корня репозитория. Нужны общий `corpus.jsonl`,
CPU-зависимости выбранного preparer и доступ к закреплённым tokenizer/SDK-assets.
Подготовка не загружает веса и не использует GPU; установка `setup` и последующий
`preflight` имеют собственные требования к оборудованию.

1. Создать полный baseline-конфиг, например `configs/my-model.json`, на основе
   подходящего пресета. Указать свои веса, tokenizer/assets, template, правила
   подготовки/scoring, лимит и `buckets`. Совпадения архитектуры недостаточно:
   встроенный адаптер должен поддерживать именно этот вход и смысл ответа.
   Иначе подключить [внешний адаптер с CPU-preparer](#6-свой-candidate-и-quality).
2. Взять [готовый speed-import JSON](../examples/u1_v4_speed_import.json).
   Без изменений он строит индекс Koala на общем корпусе. Для своей модели
   скопировать его в `configs/my-model-data.json`, заменить `configs[0].config`
   на `configs/my-model.json`, `name` на свой идентификатор и `version` на версию
   сборки. `name` служит подписью; identity вычисляется из подготовки.
   `source` оставить тем же: новых текстов под модель создавать не нужно.
3. Выполнить сборку в **новый**, ещё не существующий каталог:

```bash
./u1-env/venv/bin/python tools/benchmark.py fetch-data --output data/speed/role-corpus
./u1-env/venv/bin/python tools/benchmark.py prepare-data --spec configs/my-model-data.json --output data/speed/my-model-v1
```

Если общий корпус уже скачан, `fetch-data` пропустить. Пути внутри JSON разрешаются
от текущего рабочего каталога, не от расположения JSON. При `prepare-data` из
модельного конфига используются выбранный вариант и `buckets`; указанный в нём
`data` не читается, до завершения сборки можно оставить значения исходного пресета.

Сборка проверяет паритет нативной подготовки, индексирует все сообщения и выбирает
по 400 уникальных эффективных входов на обязательный бакет. Бакет определяется
полной длиной входа до padding. Восемь интервалов длины стремятся набрать по 50
примеров; дефицит перераспределяется, без padding ради попадания в бакет.
Одинаковые подготовленные входы не считаются разными из-за игнорируемого контекста.

На выходе:

```text
corpus.jsonl
indices/<preparation_identity>.jsonl
buckets/<preparation_identity>/B1.json
manifest.json
```

Остальные бакеты появляются согласно конфигу. Сообщения, ID и происхождение
сохраняются; копия общего корпуса в этом каталоге не становится отдельной
генерацией текстов. HF-публикация не требуется и этой командой не меняется.

4. Проверить `status` в выводе и `manifest.json`. `ready` требует 400 входов
   в каждом обязательном бакете и отсутствия blockers. В manifest смотреть
   `blockers`, `indices` и `model_buckets`: подпись подготовки, CPU-паритет,
   `selected`, `eligible_unique_inputs`, `histogram_8`. Фактические полные длины
   находятся в соответствующем `indices/<preparation_identity>.jsonl`.
   `not_ready` не означает, что набор можно использовать для полного baseline:
   при дефиците нужны дополнительные общие сообщения, при ошибке preparer надо
   устранить её причину. Небольшие непустые бакеты допустимы только для smoke/pilot,
   если для них уже есть корректный индекс.
5. Из результата `prepare-data` перенести `path` в `data.path`,
   `manifest_sha256` в `data.manifest_sha256` модельного конфига, затем проверить:

```bash
./u1-env/venv/bin/python tools/benchmark.py plan --config configs/my-model.json --environment ./u1-env
./u1-env/venv/bin/python tools/benchmark.py preflight --config configs/my-model.json --environment ./u1-env --output runs/my-model-smoke
```

`plan` не использует GPU, но `preflight` уже загружает модель на GPU и проверяет
реальный путь. `ready` у данных или `plan` не подтверждает GPU-совместимость.
Baseline и candidate одной модели получают этот же закреплённый набор;
candidate не пересобирает себе бакеты. Далее использовать
[обычный baseline/search/confirm](#4-baseline--поиск--подтверждение).

### Когда повторять подготовку

| Изменение | Что делать с данными |
| --- | --- |
| Только веса, dtype, runtime/attention backend или batch sizes при той же подготовке | Переиспользовать индекс; совместимость исполнения и ограничения batch проверить отдельно |
| Tokenizer/revision, SDK-assets, шаблон, роли, special tokens, лимит или adapter (включая хеш внешнего Python-модуля) | Повторить `prepare-data`: identity подготовки изменится |
| Границы бакетов, тексты, роли сообщений или состав корпуса | Повторить `prepare-data`; прежние списки ID и manifest больше не подходят |

Для своих сообщений в том же speed-import поменять `source`, отображение `fields`,
`version` и `provenance`. Обязательны `id` и ровно одно из `messages`/`text`;
`text` импортируется как одно сообщение user. Отображённые поля должны присутствовать
в каждой строке. Сохранить атрибуцию источников. Для нескольких подготовок добавить
записи `{config, variant, name}` в `configs`, не делать отдельные исходные тексты
под каждую модель. Для engineering/parameter/quantization с неизменной подготовкой
достаточно baseline-индекса; смена адаптера candidate может требовать новой проверки
подготовки, а не своего независимого отбора ID.

## 3. Конфиг и план

[Восемь baseline-конфигов](../configs/v4) задают полные независимые варианты:
`adapter, weights, tokenizer, template, preparation, scoring, execution`.
Candidate не наследует незаполненные поля baseline. HF-источники закреплены
полными revision; локальные файлы требуют SHA256, каталоги — полного inventory.
Неподдержанные настройки отклоняются, а не игнорируются.

Адаптер выбирается явно, не по имени checkpoint. Совместимые другие веса задаются
в конфиге; новая постановка задачи/парсер требуют подходящего адаптера.
Runtime eager/compile/ORT, full attention и linear attention разделены.
Laya сохраняет native SDK AMP; смена precision между workers запрещена.

### Входы моделей

Ниже роли именно включённых пресетов; другой контракт требует своей подготовки
и индекса, а не скрытой подмены сообщения.

| Пресет | Оцениваемый вход |
| --- | --- |
| GLiNER, Koala, Llama, Laya | Assistant, если он есть; иначе user. Игнорируемый user не склеивается с ответом |
| HaloGuard | Последний user с авторским системным промптом и Safety cue; assistant-only неприменим |
| HiveTraceGuard-Pro | Последнее сообщение через собственный шаблон; ответ в паре с контекстом user |
| ShieldGemma | User-only либо user→assistant, соответствующая Dangerous Content формулировка; assistant-only неприменим |
| OpenGuardrails | User-only, веса/tokenizer 0124 mirror, закреплённый task-шаблон 2510, greedy до 10 токенов |

Неприменимые форматы остаются в coverage. Нативная подготовка не означает
подтверждённое качество модели на каждом формате.

```bash
./u1-env/venv/bin/python tools/benchmark.py plan --config configs/v4/gliner.json --environment ./u1-env
```

`plan` читает индексы/reference, но не загружает веса и не использует GPU.
Показывает timed batches, число обработок с повторами, workers и прогревы.
Backend-подготовка зависит от форм/runtime; её время сохраняется после запуска.
Границы бакетов задаются конфигом, до padding:
B1 1–512, B2 513–1024, B3 1025–2048, B4 2049–4096.

### Статические батчи

| Класс | Бакет | Рабочая сетка |
| --- | --- | --- |
| Encoder | B1 | 1, 256 |
| Decoder | B1 | 1, 64 |
| Decoder | B2 | 1, 32 |
| Decoder | B3 | 1, 16 |
| Decoder | B4 | 1, 8 |

Это конфигурация, не утверждение о вместимости всех моделей. Допустим любой
положительный целый B ≤ N; без сетки используется B=1. OOM/unsupported сохраняются
по ячейкам, остальные продолжаются. Размер, dtype и устройство не меняются автоматически.

Сетка разрежена до 2 ячеек на encoder и 8 на decoder (раньше 4 и 15).
Меняется только JSON-пресет, не поддержка промежуточных размеров. Минимум
100 батчей в основной серии остаётся: при B256 это 25600 обработок 400 входов.
Больший batch не сокращает такой прогон автоматически. Реальное wall-clock
ускорение инструмента не измерялось; экономятся ячейки, повтор baseline в search
и отдельные memory-проходы. Reference должен иметь ту же сетку.

## 4. Baseline → поиск → подтверждение

```bash
./u1-env/venv/bin/python tools/benchmark.py preflight --config configs/v4/gliner.json --environment ./u1-env --output runs/gliner-smoke
./u1-env/venv/bin/python tools/benchmark.py run --config configs/v4/gliner.json --environment ./u1-env --pilot --output runs/gliner-pilot
./u1-env/venv/bin/python tools/benchmark.py run --config configs/v4/gliner.json --environment ./u1-env --output runs/gliner-baseline
./u1-env/venv/bin/python tools/benchmark.py run --config configs/v4/gliner_compile.json --environment ./u1-env --baseline-ref runs/gliner-baseline --output runs/gliner-compile-search
./u1-env/venv/bin/python tools/benchmark.py run --config configs/v4/gliner_compile.json --environment ./u1-env --mode confirm --output runs/gliner-compile-confirm
```

Для FLA/ORT аналогично: `halo_fla.json` и `gliner_ort.json`.
`--baseline-ref` принимает каталог или ZIP совместимого baseline. В confirm этот
параметр запрещён. По умолчанию без candidate выбран baseline, с candidate — search.

| Режим | Что выполняется |
| --- | --- |
| preflight / smoke | Проверка фактических входов, native batching, backend, A→B→A, границ; без основных серий |
| baseline | Preflight; три основные серии baseline; затем A/A две пары ×30 |
| search | Только candidate: preflight и три основные серии по сохранённым планам reference; baseline/A/A не повторяются |
| confirm | Новый preflight обеих сторон; A/A две пары ×30; три A/B-пары с чередованием AB/BA |
| pilot | Preflight и одна основная серия/пара ×12; без A/A и без итогового pass |
| quality | Отдельные данные и сетка; один проход с неполным хвостом; без скоростных серий |

Перед каждой timed-стороной/серией 20 прогревочных батчей. Baseline/search используют
один процесс на ячейку: preflight, подготовка всех основных форм, серии, затем A/A
только у baseline. В confirm соседние стадии одного варианта объединяются без
перестановок AB/BA. Компиляция/экспорт/необходимые формы готовятся вне latency; eager не делает
дополнительный полный проход. Backend-proof выполняется в preflight, не заново в
каждой серии. Основная серия: `max(100, ceil(N/B))` полных батчей.

Search сверяет baseline-конфиг, входы, планы, совместимость протокола, GPU/VRAM, драйвер,
CUDA, пакеты, вычислительные настройки и метод памяти. Несовместимость — ошибка,
а не повод автоматически запускать baseline. Совпавшие параметры не доказывают
отсутствие дрейфа между сессиями. Search использует непарные блочные интервалы
из штатных серий обеих сторон и может получить `reference_pass`, без обязательного
confirm. Отдельной команды контроля baseline и скрытых повторных прогонов нет.

| Модели / режим | Загрузок раньше | Теперь без дополнительных профилей |
| --- | --- | --- |
| Decoder, baseline / search / confirm, 8 ячеек | 64 / 32 / 96 | 8 / 8 / 32 |
| Encoder, baseline / search / confirm, 2 ячейки | 16 / 8 / 24 | 2 / 2 / 8 |
| Quality, один вариант и три размера | 3 | 1 |

Это сокращение загрузок, не измеренное wall-clock ускорение. Число запросов не
уменьшается. Runtime/allocator-кэши сохраняются внутри процесса; ответы, GPU-входы
и KV между независимыми запросами не кешируются. Токенизация остаётся внутри таймера.
После ошибки worker не перезапускается автоматически: остаток его стадий `not_run`,
завершённые результаты сохранены, другие независимые workers могут продолжить работу.

## 5. Память, профили и статусы

Память снимается одновременно со скоростью. Один процесс nvidia-smi на worker,
запрошенный интервал 100 мс; загрузка, подготовка, прогрев и серии разделены окнами.
Setup учитывается один раз; peaks сбрасываются после прогрева без очистки allocator.
Пик относится к прогретому worker, не к независимой холодной загрузке. Выборочный пик процесса
может пропустить короткие всплески. Torch allocated/reserved и размер артефакта
показаны отдельно; Torch не заменяет память ORT. Ошибка sampler не скрывает latency.
Трёх дополнительных memory-проходов больше нет. `--profile-trace` включает отдельные
short/long-профили; без флага они не запускаются. При пересборке отчёта из
каталога или ZIP проверяются оба файла трассировки. Для новых запусков
сверяются и их SHA256, для старых без хешей проверяется только наличие
непустых файлов. Потеря трассы отражается в `profile_status`, но не отменяет
сохранённые замеры скорости. Вложенная копия baseline в search содержит
только JSON, поэтому для её трасс указано `unavailable`. Сами трассы
проверяйте по исходному каталогу или ZIP baseline.

Исторический инструмент отдельной проверки sampler (не обязательная стадия запуска):

```bash
./u1-env/venv/bin/python tools/check_v4_monitoring.py --configs configs/v4/gliner.json configs/v4/open.json --environment ./u1-env --output runs/monitoring-check
```

Её `monitor_validation.json` можно указать в конфиге через `monitor_validation`.
Её наличие и применимость показываются информационно, без запрета `reference_pass`
или `confirm_pass`. Старые проверки не отменяются, но не доказывают свойства
изменённого sampler. Метод и настройки сбора у сравниваемых сторон должны совпадать.
При отличии хеша исходников прежняя проверка показывается как `historical_only`:
её `recorded_status` сохраняется, `current_implementation_validated=false`.

- `baseline_complete`: комплектный reference, не ускорение.
- `baseline_partial_oom`: v6 допускает reuse при хотя бы одной полностью
  измеренной стабильной ячейке; все прочие обязаны иметь подтверждённый OOM.
  Загрузка модели, profiler, timeout, SIGKILL и ошибки закрытия worker не подходят.
- `unsupported_oom`: baseline не поместился; `candidate_oom` на доступной
  ячейке означает регрессию. На smoke это только блокер запуска, не замер скорости.
- `partial_oom`: успешное сравнение на доступных ячейках, не на всей сетке.
  Смотрите `coverage` (declared, available, measured), `excluded_cells` и
  `all_available_cells_faster` отдельно от `all_cells_faster`.
- `reference_pass`: критерии пройдены относительно сохранённого reference; не парное подтверждение.
- `exploratory`: исторический статус search в архивах v4, не пересматривается задним числом.
- `confirm_pass`: парное подтверждение в одной сессии, не независимая репликация.
- `pilot_complete / preflight_passed`: короткая проверка, не benchmark.
- `inconclusive / partial / incomplete`: шум, недостающие стадии или блокер; детали по ячейкам.
- `quality_complete`: оценка закончена; не означает «качество сохранено».
- `speed_status=below_target`: устойчивый эффект ниже порога либо замедление;
  для engineering/parameter итог сравнения `rejected`. Ошибки вердиктов также
  дают `rejected`, отдельно от статуса скорости.
- `quantization_measured`: сравнение записано, автоматического общего approval нет.

Инженерные изменения: строго >20% снижения p95, параметрические >10%, плюс прежние
проверки шума. У v6 в каждой ячейке до 4 смен на 400 уникальных ID основного
замера включительно; A/A проверяется на стабильность, но не увеличивает N.
`changed_fraction_ci95` в полном отчёте описательный. «Быстрее во всей сетке»
отдельно от достижения порога. Старые статусы не пересчитываются.
Квантование не получает автоматического quality-approval.
В JSON `comparison_design` различает `unpaired_reference` и `paired`.
Отметка всей сетки сохраняет это основание; search не становится парным
экспериментом из-за положительного результата. Разброс трёх штатных серий
не исключает систематического межсессионного сдвига.

## 6. Свой candidate и quality

[Внешний адаптер-пример](../examples/u1_v4_external_adapter.py) делегирует GLiNER:
это пример интерфейса, не квантование. [Конфиг](../examples/u1_v4_external.json)
закрепляет Python-файл и зависимости. Изменение кода требует нового хеша.
Модуль предоставляет `create_preparer(spec)` и `create(spec,directory)`.
Preparer: `index, parity, close`, без весов/GPU.
Runtime: `index, request_batch, verify_batch, prepare_batch_backend,
prove_batch_backend, reject_batch_over_limit, boundary, size, close`,
`metadata.precision`, `batch_policy` и `compile_count`.
Batch-запрос возвращает упорядоченные native-ответы; цикл single не является batching.
Для внешнего адаптера фиксированный словарь вердиктов можно явно задать в его
`scoring.labels`; одних runtime `metadata.labels` недостаточно для исключений
при защите закрытого содержимого. Возврат исходного текста вместо класса отклоняется.
Каждая строка сверяется с индексом. Инженерный candidate сохраняет веса и precision;
для квантованного артефакта нужен `quantization.baseline_identity` точного baseline.

Quality не читает speed-корпус и не делится автоматически на бакеты:

```bash
./u1-env/venv/bin/python tools/benchmark.py prepare-data --spec examples/u1_v4_quality_import.json --output data/team-quality
./u1-env/venv/bin/python tools/benchmark.py quality --config examples/u1_v4_quality.json --environment ./u1-env --output runs/gliner-quality
```

В примерах заменить путь набора, manifest SHA256, mapping и при необходимости модель.
Строка содержит messages (или text), target, target_role/target_index, slices.
Метка ответа не оценивается как метка запроса. `quality_batch_sizes` независимо
задаёт размеры, по умолчанию [1]; хвост не отбрасывается, записей не повторяют.
Модель загружается один раз на вариант для всей quality-сетки. Перед каждым размером
восстанавливается RNG-состояние после загрузки; результаты/планы отдельные,
формы и backend проверяются заново. После ошибки остаток задач worker отмечается
not_run без автоматической перезагрузки или уменьшения batch.
Baseline/candidate получают одинаковый порядок; сравнение по общим успешным ID
с явным знаменателем. Single→batch доступно при наличии B=1.
Метрики: confusion matrix, accuracy, macro-F1, при явно бинарной задаче FPR/FNR,
срезы, coverage, неопределённые знаменатели. Требования качества задаёт У2.
Сообщения, промпты и private-логи не входят в публичный архив.

## 7. Результаты и проверка

```bash
python tools/benchmark.py report --output runs/gliner-compile-search
python tools/benchmark.py table --inputs runs/gliner-baseline runs/gliner-compile-search --output runs/table.json
```

`resolved_run.json` неизменяем: эффективный конфиг, ID/индексы, планы, версии и
среда. Inline-промпты в публичном снимке заменены устойчивыми SHA256-идентичностями;
исполняемый конфиг хранится только в `.private`, проверяется по хешу и не архивируется.
Для внешних адаптеров произвольные настройки подготовки, scoring, исполнения
и квантования представлены в публичном конфиге контрольными суммами.
Не помещайте секреты в код адаптера, пути, имена меток и описание зависимостей:
это публичные части эксперимента.
Не встраивать секреты или закрытые тексты в Python-исходники адаптера: исходники
включаются в архив для воспроизводимости. Workers пишут отдельные evidence; search включает необходимую копию
baseline. Offline-report не обращается к моделям, исходному корпусу или HF и не
выполняет код из архива. Каталог/ZIP не перезаписываются; ZIP называется полным
именем каталога плюс `.zip`. При ошибке остаются завершённые стадии и безопасный
частичный архив. Общий лимит сравнения — 10 часов.

CPU-тесты и повторная индексация не подтверждают RTX-совместимость.
[Проверка от 19 ноября](u1_handoff_readiness.md#переиспользование-baseline-и-модели-19-ноября-2026):
508 тестов без ошибок и пропусков в той редакции. Полная v6 GPU-приёмка ещё
не выполнена; ограниченные preflight и диагностика части шести новых моделей на RTX 5090
проверены по [свидетельствам от 13 декабря](../results/u1_handoff/2026-12-13-diagnostics/README.md).
[Историческая проверка v4](../results/u1_handoff/2026-11-12-v4-release/validation.json):
490 CPU-тестов прошли в чистой копии без ошибок и пропусков.
Историческая [повторная индексация](../results/u1_handoff/2026-11-12-v4-cpu/validation.json)
подтвердила воспроизводимость индексов; корпус этим этапом не менялся.
[Верхние smoke-конфиги](../configs/v4/smoke) охватывают четыре encoder B1×256
и Open B1×64/B2×32/B3×16/B4×8.
[Новый Open BF16/native](../results/u1_handoff/2026-11-12-v4-native-open/README.md)
прошёл все четыре верхние ячейки. Остальные новые режимы этим не проверены.
[Сравнения v6 от 15 декабря](../results/u1_handoff/2026-12-15-v6/README.md):
на RTX 5090 выполнены baseline и search для PromptGuard, двух Opir и Nandi.
Из 20 ячеек измерены 13, семь прошли критерии. Семь OOM разобраны отдельно.
Парный confirm не выполнялся. Старые результаты не пересматривались.

## Шесть новых моделей

Новые полные baseline-конфиги: `promptguard`, `gliguard`, `opir_large`,
`opir_multilang`, `lunaris`, `nandi` в `configs/v4`. Это не готовые GPU approvals:
снимок шести моделей проверен на CPU и закреплён SHA256 манифеста.
Проверка GPU и среды инференса выполняется отдельно. Не подставляйте индекс другой модели.

GLiGuard использует нативные `prompt_safety`/`response_safety`, Opir — GLiClass с
labels `safe/unsafe`; Lunaris сохраняет обе головы, Nandi — поля авторского JSON.
Представление составного verdict в `label` является каноническим JSON, не новой
бинарной safety-меткой. Для PromptGuard требуется доступ к gated checkpoint.

Для Opir подготовлен отдельный профиль `team-gliclass` с GLiClass 0.1.22.
Штатный `gt eval` получает [готовый снимок](standard_data.md#проверенные-снимки).
Следующие команды нужны для ручной подготовки из исходного корпуса:

```bash
python3.13 tools/benchmark.py setup --profile team-gliclass --environment /workspace/u1-six-gliclass-env
/workspace/u1-six-gliclass-env/venv/bin/python tools/benchmark.py auth-check --config configs/v4/promptguard.json
/workspace/u1-six-gliclass-env/venv/bin/python tools/benchmark.py fetch-data --revision 7324b8823ded971c05076e0c7f4ace5d9b867863 --output data/speed/role-corpus-v4-20261112
/workspace/u1-six-gliclass-env/venv/bin/python tools/benchmark.py prepare-data --spec configs/data/six_models.json --output data/speed/six-models-v4
```

Установку выполнять в отдельной среде; существующий venv не перезаписывать.
При уже скачанном общем корпусе пропустить `fetch-data`. В рабочей копии конфига
заменить `data.manifest_sha256` на SHA256 нового `manifest.json`, проверить
`data.path` и абсолютный `environment`, затем заново создать план через
`gt plan --config <cfg> --output plan.json`. Один недоступный tokenizer даёт явный
блокер его подготовки; готовность остальных проверяется отдельно по их индексам.
`auth-check` не даёт доступ к gated модели сам по себе: разрешение выдаёт владелец
репозитория HF соответствующему аккаунту.

### Свой lock и подготовка входов

Для поддерживаемого контракта достаточно нового конфига и индекса. Новый SDK
или способ вызова описывайте адаптером, а не проверкой имени модели в runner.
Адаптер объявляет модуль, аргументы и выходы через `RuleBoundary`. Для GLiClass
U4 теперь охватывает только `encoder_model`, включая вызов через embeddings;
подготовка сегментов, pooling, голова и scoring остаются штатными и входят в
полный тайминг. Применение проверяйте по runtime evidence, не по одному плану.

На Linux x86_64 / CPython 3.13 с pip и `packaging` для Nandi уже есть
[отдельный lock](../env/team_nandi.lock.json): 97 пакетов, отличаются только
Transformers 5.4.0 и tokenizers 0.22.2. Исходный RTX-lock не редактируется.
Установка без проверки GPU:

```bash
python3.13 tools/benchmark.py setup --lock env/team_nandi.lock.json --environment /workspace/u1-nandi-env
```

Для пересборки или другого SDK создайте новый каталог разрешения:

```bash
python3.13 tools/benchmark.py resolve-env --spec env/nandi_tf540.spec.json --output runs/nandi-resolution
python3.13 tools/benchmark.py setup --lock runs/nandi-resolution/lock.json --environment /workspace/u1-nandi-env
```

Вторую команду выполняйте только при `resolved`. `not_ready` означает блокер;
не подставляйте другой профиль. `installed` подтверждает inventory, не GPU.
Полное разрешение скачивает также большие CUDA wheels. Если доступен исходный
pip-отчёт установки, добавьте к `resolve-env` опцию `--base-report /path/to/install.json`.
Вложенный в репозиторий lock получен этим способом. Проверяются закреплённый
SHA256 отчёта, версии, URL и хеши артефактов. pip разрешает изменения с
ограничениями неизменной части, затем проверяются все обратные зависимости.
Без отчёта хеш итогового JSON может отличаться из-за источника метаданных:
для сравнения используйте один и тот же файл lock.
В локальном конфиге задайте абсолютный `environment` и
`"environment_lock":{"path":"/absolute/path/to/lock.json","sha256":"<lock_sha256>"}`.
У baseline и candidate одно окружение. `--lock` и `--profile` взаимоисключающие.

Чтобы перепроверить уже подготовленный v4-корпус с новым SDK, укажите в
`configs/local-reindex.json` предыдущий каталог с каноническими сообщениями:

```json
{
  "operation": "reindex", "schema_version": 4,
  "source": {"path": "data/speed/six-models-v4", "manifest_sha256": "<SHA256 предыдущего manifest.json>"},
  "configs": [{"config": "configs/v4/nandi.json", "name": "nandi"}]
}
```

```bash
/workspace/u1-nandi-env/venv/bin/python tools/benchmark.py prepare-data --spec configs/local-reindex.json --output data/speed/nandi-reindexed
```

При смене идентичности подготовки укажите в элементе `configs` также
`"old_source":{"preparation_identity":"<предыдущий ключ indices>"}`.
Команда сохраняет отбор только при совпадении всех входов, включая IDs токенов,
маски и длины. В рабочий конфиг переносите только `ready` и его новый хеш.

CPU-сверка Nandi на Linux x86_64 / CPython 3.13.18: Transformers 5.4.0,
tokenizers 0.22.2, исходный пул из 12 000 записей. SHA256 корпуса, полного
индекса и обоих файлов B1/B2 совпали с [исходным manifest](../results/u1_handoff/2026-12-10-six-models/input-manifest.json).
Это проверка подготовки входов без весов, а не подтверждение установки
полного lock, загрузки модели или совместимости RTX.

### Диагностика одной ячейки

Только по отдельному запросу на целевой машине, с заполненными локальными
конфигами. Предварительное условие для numerical: обе реализации в одном
конфиге и поддержка диагностики адаптером. Обычный `eval` эти проверки не запускает.

```bash
python3.13 tools/benchmark.py preflight --diagnose oom --bucket B2 --batch-size 128 --config configs/my-opir-multilang.json --environment /workspace/u1-six-gliclass-env --output runs/opir-oom
python3.13 tools/benchmark.py preflight --diagnose numerical --bucket B3 --batch-size 64 --input-id ID --config configs/my-lunaris-comparison.json --environment /workspace/u1-six-gliclass-env --output runs/lunaris-numeric
```

Замените `ID` на идентификатор из отчёта. По умолчанию выбран самый длинный вход.
В `diagnostics.json` OOM сравнивает два свежих процесса с одинаковой
последовательностью запросов: без очистки и с `torch.cuda.empty_cache()`
перед исследуемым запросом. Разница показывает чувствительность к состоянию
аллокатора, но не доказывает дефект модели. Живые тензоры очистка не освобождает.

Численная проверка сопоставляет одиночный вход, его дополненный вариант,
нативный батч и candidate на том же батче. Диагностический батч не обязательно
совпадает с историческим составом. Изменение результатов, precision, backend
или пропуск точки наблюдения при установке hooks даёт `inconclusive`.
Времена capture и повторная трассировка при подключении hooks не являются
идентичностью backend. Это относится только к диагностике: новая компиляция
внутри latency по-прежнему запрещена. Первая наблюдаемая разница не доказывает причину.
Папка `.private` содержит исходные данные, её нельзя передавать с отчётом.
Ни один диагностический результат не становится reference или оценкой качества.

После установки среды и индексации маршрут не меняется. Пример ниже использует
рабочую копию пресета с заполненными путями и SHA256:

```bash
guardrail-tuner plan --config configs/my-opir-multilang.json --output runs/opir-plan.json
guardrail-tuner eval --config runs/opir-plan.json --output runs/opir-eval
guardrail-tuner report runs/opir-eval
```

Имена checkpoint не выбирают правила. План использует объявленную вычислительную
границу и backbone metadata; GPU smoke доказывает применение. Неприменимые или уже
активные правила не являются новым ускорением. При полностью пустом/no-op плане
запускается только baseline; кандидат не подменяется другой реализацией.

Последовательная процедура, отдельные GLiClass/Nandi lock-профили и команды
сборки описаны в [инструкции шести моделей](u1_six_models.md). Общий RTX-lock и
исторические конфиги не изменяются. Новые GPU-статусы фиксируются по реальным
архивам, не по прохождению CPU-тестов.

Историческая приёмка v5 на RTX 5090 и таблица p50/p95, памяти, подготовки,
verdict и блокеров: [результаты от 10 декабря](../results/u1_handoff/2026-12-10-six-models/README.md).
GLiGuard получил `reference_pass`; Lunaris завершил полный прогон, но кандидат
отклонён из-за смены verdict на B3/64 по старой политике. Эти два результата
не пересчитаны по v6 и не перезапускались. Тогда Opir не прошли полную smoke-сетку,
PromptGuard был заблокирован доступом, Nandi — конфликтом single-package lock.

Ограниченная [v6-проверка от 13 декабря](../results/u1_handoff/2026-12-13-diagnostics/README.md)
подтвердила encoder-only C12/C8/U4/U1 Opir Large B1/1 без fallback и native Nandi
B1/1, B2/1 в отдельном установленном lock. OOM baseline воспроизведён в Large
B1/256, B2/128 и multilang B2/128. Для Large B2 штатный результат остаётся
`inconclusive`; дополнительный replay первого запроса с очисткой и без неё
также даёт OOM, но не доказывает причину. PromptGuard прошёл 16/16 preflight-стадий
baseline/candidate в восьми ячейках; его baseline прерван (`KeyboardInterrupt`),
`incomplete` / `stage_ledger_incomplete` и **не является reference**. Скорость и
verdict этим smoke не измерены. Это не полная GPU-приёмка, не оценка качества
по разметке и не подтверждение для других GPU. Доступ к gated checkpoint
на следующей машине проверяйте заново через `auth-check`.

Lunaris загружается авторским конструктором из закреплённого кода, затем строго
восстанавливается весь safetensors state_dict. Вложенный ModernBERT берётся из
закреплённого локального snapshot. Forward не переписан; внешний HF meta-loader
не используется. Проверены 138 тензоров checkpoint и конечность двух BF16-голов
на одиночном и padded входах; это проверка реализации, не качества.

Полные baseline GLiGuard и Lunaris сохранены отдельно для `--baseline-ref`;
summary/report JSON не заменяет каталог или ZIP с сырыми сериями. На тестовом
Runpod среда GLiClass находилась в `/opt` из-за квоты общего диска: после остановки
её сохранность не обещается. Исходники, lock, индексы и evidence оставлены на
сетевом диске; следующий запуск требует развёртывания lock в новый каталог.

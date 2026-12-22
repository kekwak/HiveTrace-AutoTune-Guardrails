# RTX 5090: диагностика 13 декабря 2026

Ограниченная GPU-проверка v6, не полный baseline/search/confirm и не оценка
качества. Сверены только JSON через `zipfile`, включая два вложенных ZIP;
код из архивов не исполнялся. Новых GPU-запусков при этой сверке не было.
Здесь нет сырых серий, текстов, ID входов, локальных путей или логов.
[Санитизированные свидетельства и SHA256](evidence.json) содержат исходные
статусы и хеши выбранных JSON, а не замену исходным архивам/reference.

## Фактические исходы

| Проверка | Наблюдение | Граница вывода |
| --- | --- | --- |
| Opir Large B1/1 | Baseline и candidate прошли preflight; C12/C8/U4/U1 применены к `model.model.encoder_model`, `fullgraph=true`, `fallback=false`, compile/capture count 4/4 | Проверен encoder-only путь, не compile всего GLiClass SDK и не полная сетка |
| Opir Large B1/256 OOM | Обе ветви: короткий запрос passed, исследуемый oom; диагностика `passed` | Гипотеза `capacity_or_live_allocation_pressure`, не доказанная причина |
| Opir Large B2/128 OOM | Обе ветви: oom уже на первом коротком запросе; `inconclusive`, `failure_before_suspect` | До штатной интервенции перед исследуемым запросом выполнение не дошло |
| Opir multilang B2/128 OOM | Обе ветви: короткий запрос passed, исследуемый oom; диагностика `passed` | Та же гипотеза давления памяти, не доказательство фрагментации |
| Nandi | Отдельный lock установлен; native B1/1 и B2/1 прошли preflight, BF16/eager/SDPA | Только batch=1, без candidate, больших батчей или полной генерационной сетки |
| PromptGuard | 16/16 preflight-стадий passed: baseline/candidate, B1/1,256; B2/1,128; B3/1,64; B4/1,32 | Восемь ячеек, `measured=0`; speed/verdict `not_measured` |

В Opir внешний SDK остаётся eager: `backend_actual=eager` не отменяет вложенное
encoder-only применение правил, подтверждённое `team_rules.boundary`.
Во всех трёх OOM-диагностиках `normal_timing=false`, `automatic_adjustments=false`,
`causal_proof=false`. `passed` означает завершённое сравнение, а не отсутствие OOM.

### Дополнительный replay Opir Large B2

`first-control` и `first-clear` выполнены в разных процессах с совпадающими
хешами конфигурации, входов и runtime; первый батч совпадает со штатным replay.
В каждой ветви ровно один вызов и CUDA OOM; `clear_executed=false/true`.
В дополнительной ветви очистка выполнялась непосредственно перед **первым**
запросом, а не перед недостигнутым suspect штатной диагностики.
Это отдельное свидетельство: очистка не устранила OOM первого запроса;
штатный `inconclusive` не повышается до `passed`, причина не доказана.
`first-batch-replay.py` только прочитан и хеширован, не запускался.

### PromptGuard: baseline не reference

`baseline.zip/status.json`: `failed`, `KeyboardInterrupt`;
`summary.json`: `incomplete`, `complete=false`, `stage_ledger_incomplete`.
`eval-metadata.zip`: `failed`, `baseline_reused=false`, `complete=false`;
вложенная сводка baseline также неполна. Это не `baseline_complete` и не
`baseline_partial_oom`. Из этого запуска нельзя выводить ускорение или verdict
acceptance; завершённые отдельные стадии не заменяют полный reference.
На smoke применены U4 и U1 при batch=1, только U4 при больших батчах;
C12 пропущен, U1 для больших батчей пропущен явно.
Пропуск U1 при batch > 1 — политика команды, не ограничение CUDA Graphs.

## Среда и происхождение

RTX 5090, VRAM 33 670 758 400 bytes, driver 595.112.07, CUDA 13.0,
Torch 2.11.0+cu130. Python 3.13.14 для Opir/Nandi, 3.13.15 для PromptGuard.
GLiClass 0.1.22 / Transformers 5.20.1 / tokenizers 0.23.3;
Nandi: Transformers 5.4.0 / tokenizers 0.22.2, отдельный lock.
Его receipt подтверждает inventory, но сам по себе не GPU; GPU-свидетельство
для Nandi находится именно в `nandi-preflight.zip`.
SHA256 четырёх исходных архивов, двух вложенных ZIP, replay-скрипта и выбранных
JSON указаны в `evidence.json`; архивы и raw data в репозиторий не копировались.

GLiGuard и Lunaris здесь не перезапускались. [История v5 от 10 декабря](../2026-12-10-six-models/README.md)
не изменена: GLiGuard `reference_pass`, Lunaris `rejected` за одну смену verdict
по прежней политике. Новая политика v6 не пересчитывает эти результаты.
Ни одна из новых диагностик не доказывает ускорение, сохранение качества или
совместимость других GPU. Полная v6 GPU-приёмка остаётся незавершённой.

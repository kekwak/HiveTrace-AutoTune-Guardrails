# Документация CLI и У1

Начните с [шести команд CLI](cli_quick_reference.md). Для стандартного запуска
достаточно установленного пакета. Низкоуровневый измеритель и инструменты
подготовки собственных данных запускаются из репозитория.

Исполняемый план v2 содержит конфиг schema 4. Новые результаты имеют версию 6,
протокол скорости — `u1-static-batch-v4-reuse-v1`, протокол качества У1 — 2.
Версии корпуса, плана и отчёта независимы.

## Текущие документы

- [Изменения в v0.2.0](releases/v0.2.0.md): совместимость и переход с v0.1.0.
- [Docker и Runpod](container.md): сборка, модельные среды и проверка образа.
- [Руководство CLI](cli-guide.md): установка, запуск, HTTP и миграция с v1.
- [Инструкция У1](u1_handoff.md): контракты моделей, baseline, сравнения, диагностика.
- [Протокол](measurement_protocol_v1.md): стадии, критерии, шум, память и quality.
- [Готовые данные](standard_data.md): 16 пресетов, три снимка, проверка целостности и офлайн-кеш.
- [Корпус](speed_dataset.md): модельные бакеты и отличие от старых пересечений.
- [Результаты v6 на RTX 5090](../results/u1_handoff/2026-12-15-v6/README.md)
  и [архив с контрольными суммами и оригиналами](results_archive.md).

Для новых запусков используйте [configs/v4](../configs/v4) и примеры
[speed import](../examples/u1_v4_speed_import.json),
[quality import](../examples/u1_v4_quality_import.json),
[quality config](../examples/u1_v4_quality.json),
[external config](../examples/u1_v4_external.json) и
[external adapter](../examples/u1_v4_external_adapter.py).
Другие, более ранние JSON-примеры и configs не переводились автоматически на schema 4.

## Архив и карточки

- [План работ У1](u1_protocol_plan.md), [режимы baseline](baseline_modes.md),
  [готовность](u1_handoff_readiness.md) и [замеры CLI в ноябре](../results/u1_handoff/2026-11-26-cli-eval/README.md)
  относятся к указанным в них версиям. Они не подтверждают GPU-проверку текущего пакета.

- [Протокол v0.1](measurement_protocol.md), [screening 30–31 октября](benchmark.md),
  [T4 skeleton](team_environment.md) и [исходный smoke среды](team_environment_smoke.md)
  описывают свои этапы, не текущие команды/критерии.
- [Тезисы и текст выступления 4 ноября](u1_sync_brief.md) сохранены как архив;
  их нельзя переносить в новую презентацию как текущий статус без обновления.
- [HF-карточка v3](hf_dataset/README.md) и [карточка ролевого v4](hf_dataset/README_v4.md)
  описывают соответствующие снимки данных. В шаблонах карточек `__REPO_ID__`
  при экспорте заменяется на идентификатор датасета.
  Ревизии, которые использует установленный CLI, заданы в [каталоге](../configs/standard_data.json).
- `gt report` читает завершённые результаты v4/v5/v6 без пересмотра старых статусов.
  Совместимый baseline можно использовать в новом сравнении через `gt eval --baseline-ref`.

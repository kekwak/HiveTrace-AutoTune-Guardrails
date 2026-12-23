# Исторические результаты

[Исходное дерево результатов](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/tree/60093f4350c4ffc055786aa89c63c9a36c1ad85d/results)
зафиксировано до очистки. [Инвентарь](../results/archive_inventory.json) содержит
размеры, Git blob ID и SHA256 исходных файлов. Для пяти ZIP ниже сверены размеры и
идентификаторы объектов на GitHub. Они занимали 231 002 344 байта в рабочем дереве;
история Git не переписана.

| Исходный файл | SHA256 |
| --- | --- |
| [accuknox-eval.zip](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/blob/60093f4350c4ffc055786aa89c63c9a36c1ad85d/results/u1_handoff/2026-11-26-cli-eval/accuknox-eval.zip) | `4323c3ba3ad385ed03251913cec1736a93f72f2aed0c24eb5daca65ada188221` |
| [accuknox-repeat-eval.zip](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/blob/60093f4350c4ffc055786aa89c63c9a36c1ad85d/results/u1_handoff/2026-11-26-cli-eval/accuknox-repeat-eval.zip) | `e974967296547068b2abdbbf7c86907b5bd9694585b3174b2165cc2a3129d2a8` |
| [protectai-eval.zip](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/blob/60093f4350c4ffc055786aa89c63c9a36c1ad85d/results/u1_handoff/2026-11-26-cli-eval/protectai-eval.zip) | `2bddcc24511ddbd8ff76be8b5ae740c21051e35e97cf85961e48c06bcea86c3d` |
| [accuknox-baseline.zip](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/blob/60093f4350c4ffc055786aa89c63c9a36c1ad85d/results/u1_handoff/2026-11-26-new-families-baseline/accuknox-baseline.zip) | `4bb29bd0a270123b7af40be96d02cf144d955f041db81710380d46a2b9c8724d` |
| [protectai-baseline.zip](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/blob/60093f4350c4ffc055786aa89c63c9a36c1ad85d/results/u1_handoff/2026-11-26-new-families-baseline/protectai-baseline.zip) | `a93a5a949672e0f7d5cc264ba2735329a22f8181fd46d816b7c9751f957d41a7` |

Для `gt report` или `--baseline-ref` скачайте исходный ZIP и сверьте SHA256.
Для reference нужен совместимый архив **baseline**, а не сводка или архив сравнения.
[Сводки по ячейкам](../results/archive_baseline_reports.json) содержат числа,
статусы и контрольные суммы полных отчётов для десяти доступных архивов v5.
Сравнение выполняется по каноническому JSON офлайн. У ProtectAI eval при
сравнении со встроенным отчётом читатель добавляет `rule_evidence`; исходные
числа и статус совпадают.

Совместимость v4 и v6 в CI проверяется на [тестовых архивах](../tests/test_archive_compatibility.py).
[Исторические сводки v6](../results/u1_handoff/2026-12-15-v6/README.md)
не заменяют отсутствующие первичные ZIP. Диагностика и smoke не являются
подтверждением ускорения. [Индексы данных](standard_data.md) хранятся отдельно.

**Обновление 20 декабря 2026:** [#24](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/pull/24)
изменил управление пулами CUDA Graphs и исключил C12 для Nandi.
[Отдельная заметка к результатам 15 декабря](../results/u1_handoff/2026-12-15-v6/README.md#обновление-20-декабря-2026)
отделяет исторические OOM и `rejected` от [проверки подготовки и replay на RTX 5090](../results/u1_handoff/2026-12-20-graph-replay.md).

**23 декабря 2026:** [релизный wheel на RTX 5090](../results/u1_handoff/2026-12-23-release-v010.md).
Повторный `eval` для PromptGuard и обоих Opir ограничен batch=1.
В сводке также описана проверка `run` и `serve`, включая Nandi без замера скорости.

## Трассы профилирования

Исходные сжатые трассы занимали ещё 23 733 807 байт. Всего из рабочего
дерева убрано 254 736 151 байт ZIP и gzip. Сводки и списки операторов остаются
в репозитории. Для повторного аудита используйте исходные файлы из того же коммита:

- [comparison/gliner/onnx_vs_compile](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/tree/60093f4350c4ffc055786aa89c63c9a36c1ad85d/results/comparison/gliner/onnx_vs_compile/traces) (5 файлов)
- [optimization/gliner-compile](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/tree/60093f4350c4ffc055786aa89c63c9a36c1ad85d/results/optimization/gliner-compile/traces) (4 файлов)
- [optimization/haloguard-fla](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/tree/60093f4350c4ffc055786aa89c63c9a36c1ad85d/results/optimization/haloguard-fla/traces) (4 файлов)

Для локального восстановления одного файла из полной истории Git:

```bash
git restore --source=60093f4350c4ffc055786aa89c63c9a36c1ad85d -- results/comparison/gliner/onnx_vs_compile/traces/C1_dynamic_legacy_long.json.gz
```

Перед аудитом проверьте SHA256 по инвентарю. Восстановление не нужно для
обычного запуска CLI или повторного чтения архивов измерителя.

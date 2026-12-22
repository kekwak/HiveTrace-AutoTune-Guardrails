# CUDA Graphs: проверка 20 декабря 2026

В четырёх ячейках, где [15 декабря](2026-12-15-v6/README.md) кандидат
не смог подготовить графы, на [ревизии 293af56](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/commit/293af56e069888ac9446087d3ed13ad63db50762)
подготовка всех форм прошла без OOM. Проверка относится к [#24](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/pull/24),
не к релизному wheel. RTX 5090, драйвер 595.112.13, PyTorch 2.11.0+cu130, batch=1.

| Модель | Бакет | Уникальных длин на 400 входах | Применённые правила | Проверок replay |
|---|---|---:|---|---:|
| PromptGuard | B3 | 330 | u4, u1 | 8 |
| PromptGuard | B4 | 363 | u4, u1 | 8 |
| Opir Multilang | B2 | 277 | c12, c8, u4, u1 | 8 |
| Opir Large | B2 | 283 | c12, c8, u4, u1 | 8 |

Сравнивали один и тот же скомпилированный кандидат с replay и без него.
Восемь вызовов на ячейку включали повторы короткого и длинного входов
и разные сообщения одной длины. Повторных захватов и смен вердикта не было,
максимальная абсолютная разница логитов равна нулю во всех четырёх ячейках.
Первые попытки PromptGuard B3 (`OfflineModeIsEnabled`) и Opir Multilang B2
(`LocalEntryNotFoundError`) остановились при загрузке, до проверки графов.
Таблица описывает завершённые проверки.

Это не сравнение с baseline, не оценка всех 400 вердиктов и не замер скорости.
Вывод не распространяется на OOM baseline при больших батчах или на Nandi.

## Источники

SHA256 локального сценария `u1-pr24-replay.py`:
`ee5070c8a8ce372569cfce379310d66feb1093d6a9da1a5cd51c8a3c77faefe9`.
Контрольные суммы локальных отчётов диагностики (исходные файлы не опубликованы):

```text
5be2b0fe958b3ae9643956c6073eb49f5c38b3dbdf4f5d0b38622ec72ba3a717  promptguard-B3-02/check.json
201a16303f81fbcb136b5fc5e1516226948c573b26c803e6549586b8dd802728  promptguard-B4-02/check.json
ba4580243bb62a742e5b90bb4b3dfd1936d60384b92f4585c44e493a3139e331  opir_multilang-B2-02/check.json
31b454ebb830d97392ac018edaad531f7c0a08505fa7085e9c2c5eaae1e22b17  opir_large-B2-02/check.json
```

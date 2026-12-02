#!/bin/bash
# Новые правила (docs/new_rules_test_plan.md): короткий smoke всех шагов, затем полные прогоны.
# Порядок: Llama Prompt Guard batch 1 и 16, потом HiveTraceGuard-Pro.
cd /workspace/guardrails
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1
py=./u1-rtx-env/venv/bin/python
if [ "$1" = smoke ]; then
  shift
  $py rules/drive.py --new --smoke ${*:-llama hive}
  exit
fi
$py rules/drive.py --new llama
$py rules/drive.py --new --batch 16 llama
$py rules/drive.py --new hive
for r in runs/new-rules runs/new-rules-b16; do $py rules/table.py "$r" > /dev/null; done
echo "$(date '+%m-%d %H:%M:%S') TABLE DONE" >> runs/new-rules/progress.log

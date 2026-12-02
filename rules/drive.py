import json
import subprocess
import sys
import time
from pathlib import Path

PLAN = {
    "llama": ["u1", "c8", "u4", "c12", "u3"],
    "laya": ["u1", "c9", "u4"],
    "open": ["c4", "u1+u4"],
    "hive": ["c13", "c2", "u1+u4"],
    "halo": ["c2", "u1+u4", "c7"],
    "shield": ["u1+u4", "c3"],
    "koala": ["u1", "c8", "u4", "c12", "u3"],
    "gliner": ["u1", "c8", "u4", "c12"],
}
# Новые правила: полные наборы на шаг, сравнение со старым набором (шаг 1).
NEW = {
    "hive": ["c13+u4+u1", "c13+c14+u4+u1", "c13+c14+c15+u4+u1", "c13+c14+c15+c18+u4+u1"],
    "llama": ["c12+c8+u4+u1", "c12+c8v2+u4+u1", "c12+c8v2+c18+u4+u1"],
    "open": ["c16", "c16+c15", "c16+c15+c17"],
}
args = sys.argv[1:]
batch = int(args.pop(args.index("--batch") + 1)) if "--batch" in args else 1
new, smoke, fix, u5, r5 = "--new" in args, "--smoke" in args, "--fix" in args, "--u5" in args, "--r5" in args
args = [a for a in args if a not in ("--batch", "--new", "--smoke", "--fix", "--u5", "--r5")]
if fix:  # второй заход: исправленный C15 (C14 для сравнения в той же сессии), C6 и U6
    NEW["hive"] = ["c13+c14+u4+u1", "c13+c14+c15+u4+u1"]
    NEW["shield"] = ["u1+u4", "c6+u1+u4"]
    NEW["llama"] = ["c12+c8+u4+u1", "c12+c8v2+u4+u1", "c12+c8v2+u6+u4+u1"]
if u5:  # третий заход: шаблон токенизируется один раз, на запрос — только текст; четвёртый — C15 только там, где хвост в меньшей корзине
    NEW["hive"] = ["c13+c14+u4+u1", "c13+c14+u5+u4+u1", "c13+c14+c15+u5+u4+u1"]
if r5:  # пятый заход: C21 на GLiNER, U6 v2 (весь слой упакован) при batch 16
    NEW["gliner"] = ["c12+c8+u4+u1", "c21+c12+c8+u4+u1"] + (["c21+u6+c12+c8+u4+u1"] if batch > 1 else [])
    NEW["llama"] = ["c12+c8+u4+u1", "c12+c8+u6+u4+u1"]
root = Path(("runs/new-rules" if new else "runs/tune-v4") + ("-fix" if fix else "") + ("-u5" if u5 else "")
            + ("-r5" if r5 else "")
            + ("-smoke" if smoke else "")
            + (f"-b{batch}" if batch > 1 else ""))
DONE = ("baseline_complete", "exploratory", "latency_complete", "fixture_complete")
python = "./u1-rtx-env/venv/bin/python"
root.mkdir(parents=True, exist_ok=True)


def done(out):
    status = out / "status.json"
    return status.exists() and json.loads(status.read_text()).get("status") in DONE


def log(*a):
    line = time.strftime("%m-%d %H:%M:%S ") + " ".join(map(str, a))
    print(line, flush=True)
    with open(root / "progress.log", "a") as f:
        f.write(line + "\n")


for model in args or (NEW if new else PLAN):
    steps = NEW[model] if new else PLAN[model]
    base = root / model / "0-baseline"
    for i in range(int(smoke), len(steps) + 1):
        rules = (steps[i - 1] if new else "+".join(steps[:i])).split("+") if i else []
        name = f"{i}-" + "+".join(rules) if rules else base.name
        out = root / model / name
        status = out / "status.json"
        if done(out):
            log(model, name, "skip, done")
            continue
        if rules and not smoke and not done(base):
            log(model, name, "skip, no baseline")
            break
        for old in (out, out.with_suffix(".zip")):
            if old.exists():
                old.rename(old.with_name(f"{old.name}.failed-{int(time.time())}"))
        cfg = root / model / f"{name}.json"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(subprocess.check_output([python, "rules/make_config.py", model, ",".join(rules), str(batch)], text=True))
        log(model, name, "start")
        start = time.time()
        ref = ["--mode", "smoke"] if smoke else ["--baseline-ref", str(base)] if rules else []
        with open(root / model / f"{name}.log", "w") as f:
            code = subprocess.call([python, "tools/benchmark.py", "run", "--config", str(cfg), "--environment", "./u1-rtx-env",
                                    *ref, "--output", str(out)], stdout=f, stderr=subprocess.STDOUT)
        state = json.loads(status.read_text()) if status.exists() else {}
        summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
        record = {"model": model, "step": i, "rules": rules, "exit": code, "seconds": round(time.time() - start),
                  "run_status": state.get("status"), "verdict": summary.get("status"), "output": str(out)}
        with open(root / "results.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        log(model, name, "end", code, record["run_status"], record["verdict"], f"{record['seconds']}s")
log("ALL DONE")

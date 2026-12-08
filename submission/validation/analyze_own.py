"""Extract measured evidence only after downloaded artifacts pass validation."""
from collections import defaultdict
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rlvr.check_run import check_run
from rlvr.evidence import load_manifest, read_json, read_jsonl, write_json
from rlvr.evaluation import validate_protocol
from rlvr.verifiers import parse_final_line, verify_final_line

check_run("results/own")
manifest = load_manifest("own")
analysis = {"source": "own", "training": {}, "splits": {}}
for variant in ("grpo", "dapo"):
    logs = read_jsonl(f"results/own/{variant}_log.jsonl")
    meta = manifest["train"][variant]
    if len(logs) != 60:
        raise ValueError("Expected 60 real optimizer log steps")
    selected = [logs[i] for i in (0, 9, 29, 59)]
    fields = ("step", "generation", "rollout_reused", "correctness", "reward", "grad_norm",
              "frac_reward_zero_std", "completions/clipped_ratio", "entropy", "clip_ratio/region_mean")
    analysis["training"][variant] = {
        "hardware": meta["hardware"], "wall_seconds": meta["wall_seconds"],
        "peak_reserved_bytes": meta["peak_reserved_bytes"],
        "training_ids": len(meta["training_ids"]), "steps": len(logs),
        "first5": meta["first5"], "last5": meta["last5"],
        "selected_steps": [{k: row.get(k) for k in fields} for row in selected],
        "nonfinite_gradient_steps": [row["step"] for row in logs if row.get("grad_norm") is None],
    }
for split, metric in (("dev", "dev"), ("heldout", "metrics")):
    raw = Path("results/own") / f"{split}.jsonl"
    if not raw.exists():
        continue
    if split == "heldout":
        validate_protocol("results/protocol.json", source="own", metrics_path="results/metrics.json")
    metrics = read_json(f"results/{metric}.json")
    rows = read_jsonl(raw)
    by_checkpoint = defaultdict(list)
    for row in rows:
        if not row["greedy"]:
            by_checkpoint[row["checkpoint"]].append(row)
    conditional, per_task = {}, {}
    for checkpoint, subset in by_checkpoint.items():
        formatted = [r for r in subset if parse_final_line(r["text"]) is not None]
        finished = [r for r in formatted if not r["truncated"]]
        by_task = defaultdict(list)
        for row in subset:
            by_task[row["id"]].append(verify_final_line(row["text"], row["answer"], row["truncated"]))
        per_task[checkpoint] = {i: statistics.mean(v) for i, v in by_task.items()}
        conditional[checkpoint] = {
            "scope": "stochastic only, greedy excluded", "sample_count": len(subset),
            "formatted_count": len(formatted),
            "correct_given_formatted": (sum(verify_final_line(r["text"], r["answer"], r["truncated"])
                                            for r in formatted) / len(formatted) if formatted else None),
            "formatted_nontruncated_count": len(finished),
            "correct_given_formatted_nontruncated": (sum(verify_final_line(r["text"], r["answer"])
                                                         for r in finished) / len(finished) if finished else None),
        }
    ids = sorted(per_task["dapo"])
    deltas = [per_task["dapo"][i] - per_task["grpo"][i] for i in ids]
    analysis["splits"][split] = {
        "conditional_accuracy": conditional, "checkpoints": metrics["checkpoints"],
        "comparisons": metrics["comparisons"], "failures_by_family": metrics["failures_by_family"],
        "decision": metrics.get("decision"), "paired_task_count": len(deltas),
        "paired_dapo_minus_grpo_se": statistics.stdev(deltas) / math.sqrt(len(deltas)),
    }
write_json("submission/evidence/own_analysis.json", analysis)
print("Validated and extracted submission/evidence/own_analysis.json")

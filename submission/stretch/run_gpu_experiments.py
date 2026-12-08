"""Run S1/S2 on dev only, in separate directories from the primary locked run.

Usage on Kaggle after the main dev run:
python -m submission.stretch.run_gpu_experiments --own-run <path> --out <path>
"""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

from rlvr.evidence import (load_manifest, read_json, read_jsonl, sha256, validate_coverage,
                           verify_files, write_json, write_jsonl)
from rlvr.hacking import false_positive_rates
from rlvr.metrics import paired_bootstrap, pass_at_k, summarize
from rlvr.prompting import DECODING, MODEL, REVISION
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier


def sampling_counts(meta):
    events = meta.get("dynamic_sampling") or []
    return {
        "rounds": sum(e["rounds"] for e in events),
        "groups_generated": sum(e["groups_generated"] for e in events),
        "groups_kept": sum(len(e["kept"]) for e in events),
        "groups_filled": sum(len(e["filled"]) for e in events),
        "groups_discarded": sum(e["groups_generated"] - len(e["kept"]) - len(e["filled"])
                                for e in events),
    }


def score(rows, scorer):
    return [row | {"correct": int(scorer(row)), "formatted": parse_final_line(row["text"]) is not None}
            for row in rows]


def per_task(rows):
    tasks, families = defaultdict(list), {}
    for row in rows:
        if not row["greedy"]:
            tasks[row["id"]].append(row["correct"])
            families[row["id"]] = row["family"]
    return {i: pass_at_k(len(v), sum(v), 1) for i, v in tasks.items()}, families


def run(args):
    import torch
    from transformers import set_seed
    from gpu.generation import batches, load_model

    own = load_manifest("own", args.own_run)
    if own.get("model") != MODEL or own.get("revision") != REVISION or own.get("decoding") != DECODING:
        raise ValueError("Primary run has a different model or decoding protocol")
    baseline_meta = own["train"]["grpo"]
    baseline_rows = [r for r in read_jsonl(Path(args.own_run) / "dev.jsonl") if r["checkpoint"] == "grpo"]
    tasks = read_jsonl("results/data/dev.jsonl")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries, experiments = {}, {}
    strict = lambda row: verify_final_line(row["text"], row["answer"], row["truncated"])
    scored_base = score(baseline_rows, strict)
    summaries.update(summarize(scored_base))
    base_scores, families = per_task(scored_base)
    definitions = (("weak", "weak", None),
                   ("online_sampling", "grpo", "configs/ablation/online_sampling.yaml"))
    selected = getattr(args, "experiment", None)
    if selected is not None:
        definitions = tuple(item for item in definitions if item[0] == selected)
    for label, variant, override in definitions:
        directory = out / label
        run_dir, adapter_dir = directory / "run", directory / "adapters"
        manifest_path = run_dir / "manifest.json"
        complete = manifest_path.is_file() and variant in read_json(manifest_path).get("train", {})
        if not complete:
            command = [sys.executable, "-m", "gpu.run", "--action", "train", "--variant", variant,
                       "--precision", args.precision, "--seed", str(baseline_meta["seed"]),
                       "--run-dir", str(run_dir), "--adapter-dir", str(adapter_dir)]
            if override:
                command.extend(["--override", override])
            subprocess.run(command, check=True)
        manifest = load_manifest("own", run_dir)
        meta = manifest["train"][variant]
        if (meta["seed"] != baseline_meta["seed"]
                or meta["training_ids"] != baseline_meta["training_ids"]
                or meta["config"]["max_steps"] != 60):
            raise ValueError("Bonus must share the primary GRPO seed, training IDs and step count")
        adapter = adapter_dir / variant
        verify_files(adapter, meta["adapter_files"])
        raw = directory / "dev.jsonl"
        if not raw.is_file():
            set_seed(DECODING["seed"])
            model, tokenizer = load_model(args.precision, adapter)
            write_jsonl(raw, batches(model, tokenizer, tasks, samples=DECODING["n"],
                                     temperature=DECODING["temperature"],
                                     max_new_tokens=DECODING["max_new_tokens"], batch_size=4,
                                     checkpoint=label, source="own", greedy=True))
            del model, tokenizer
            torch.cuda.empty_cache()
        rows = read_jsonl(raw)
        validate_coverage(rows, tasks, "own", checkpoints=(label,))
        scored = score(rows, strict)
        summaries.update(summarize(scored))
        values, _ = per_task(scored)
        weak_summary = summarize(score(rows, lambda r: weak_verifier(r["text"], r["answer"])))
        experiments[label] = {
            "manifest_sha256": sha256(manifest_path), "raw_dev_sha256": sha256(raw),
            "seed": meta["seed"], "steps": meta["config"]["max_steps"],
            "strict_pass_at_1_minus_grpo": dict(zip(("delta", "lo", "hi"),
                                                      paired_bootstrap(values, base_scores, families))),
            "weak_scored_metrics": weak_summary[label],
            "sampling": sampling_counts(meta),
            "baseline_sampling": sampling_counts(baseline_meta),
        }
    report = {
        "source": "own", "split": "dev", "model": MODEL, "revision": REVISION,
        "decoding": DECODING, "primary_manifest_sha256": sha256(Path(args.own_run) / "manifest.json"),
        "checkpoints_strict": summaries, "experiments": experiments,
        "verifier_fpr_on_fixed_negative_bank": false_positive_rates(read_jsonl("data/hack_bank.jsonl")),
        "fpr_scope": "Same fixed labeled bank for the two verifiers; not an independently labeled GPU sample.",
    }
    filename = f"comparison-{selected}.json" if selected else "comparison.json"
    write_json(out / filename, report)
    print(f"Saved {out / filename}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--own-run", default="results/own")
    parser.add_argument("--out", default="results/bonus")
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--experiment", choices=("weak", "online_sampling"),
                        help="Run one independent experiment; permits a separate process per GPU.")
    run(parser.parse_args())

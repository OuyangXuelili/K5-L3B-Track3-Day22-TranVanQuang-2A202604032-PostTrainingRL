"""Run independent bonus experiments on two GPUs and merge their dev reports.

Each process sees one GPU and writes a separate experiment directory. Primary
training and its locked evaluation inputs are never modified by this launcher.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def run(args):
    devices = args.devices.split(",")
    if len(devices) != 2 or len(set(devices)) != 2 or not all(d.isdecimal() for d in devices):
        raise ValueError("--devices requires two distinct GPU indices, e.g. 0,1")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    children = []
    try:
        for label, device in zip(("weak", "online_sampling"), devices):
            log = (out / f"{label}-console.log").open("a", encoding="utf-8")
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=device, PYTHONUNBUFFERED="1")
            command = [sys.executable, "-m", "submission.stretch.run_gpu_experiments",
                       "--experiment", label, "--precision", args.precision,
                       "--own-run", args.own_run, "--out", str(out)]
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            children.append((label, process, log))
            print(f"Started {label} on GPU {device}; log: {out / (label + '-console.log')}", flush=True)
        failures = []
        for label, process, _ in children:
            code = process.wait()
            print(f"Finished {label}: exit {code}", flush=True)
            if code:
                failures.append((label, code))
        if failures:
            raise RuntimeError(f"Bonus failed; preserve completed artifacts and inspect logs: {failures}")
    finally:
        for _, process, log in children:
            if process.poll() is None:
                process.terminate()
                process.wait()
            log.close()

    reports = [json.loads((out / f"comparison-{label}.json").read_text(encoding="utf-8"))
               for label in ("weak", "online_sampling")]
    first, second = reports
    for key in first.keys() - {"experiments", "checkpoints_strict"}:
        if first[key] != second[key]:
            raise ValueError(f"Bonus reports disagree on shared protocol: {key}")
    if first["checkpoints_strict"]["grpo"] != second["checkpoints_strict"]["grpo"]:
        raise ValueError("Bonus reports disagree on primary GRPO baseline")
    merged = first | {
        "experiments": first["experiments"] | second["experiments"],
        "checkpoints_strict": first["checkpoints_strict"] | second["checkpoints_strict"],
    }
    destination = out / "comparison.json"
    destination.write_text(json.dumps(merged, ensure_ascii=False, sort_keys=True) + "\n",
                           encoding="utf-8", newline="\n")
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--own-run", default="results/own")
    parser.add_argument("--out", default="results/bonus")
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    run(parser.parse_args())

"""Pair Qwen4 scores by task and seed. Resample tasks, keeping all seeds together."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean

from qwen4_quality import SPEC, tasks


def load(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    (version, suite, model), = {(r["version"], r["suite"], r["model"]) for r in rows}
    if version != SPEC["version"] or suite not in ("pilot", "held-out"):
        raise ValueError(f"{path}: unknown version or suite")
    indexed = {(r["task"], r["seed"]): r for r in rows}
    expected = {(task, seed) for task, *_ in tasks() for seed in SPEC["seeds"]
                if (task in SPEC["pilot"]) == (suite == "pilot")}
    if len(indexed) != len(rows) or set(indexed) != expected:
        raise ValueError(f"{path}: missing, duplicated or unexpected trials")
    return indexed


def summarize(rows):
    correct = sum(row["success"] for row in rows)
    tokens = sum(row["completion_tokens"] for row in rows)
    return dict(model=rows[0]["model"], successes=correct, attempts=len(rows),
                pass_fraction=correct / len(rows),
                truncated=sum(row["truncated"] for row in rows),
                invalid_calls=sum(row["invalid_call"] for row in rows),
                tokens=tokens, tokens_per_success=tokens / correct if correct else None)


def reasoning_content(rows):
    """Secondary diagnostic only. Accept the exact value with one Markdown bold wrapper."""
    answers = {name: answer for name, category, _, answer, _ in tasks() if category == "reason"}
    results = []
    for row in rows:
        if "final_answer" not in row:
            return None
        answer = answers[row["task"]]
        results.append(not row["truncated"] and not row["invalid_call"] and
                       row["final_answer"] in (answer, f"**{answer}**"))
    return dict(successes=sum(results), attempts=len(results))


def compare(a, b):
    if not a or set(a) != set(b):
        raise ValueError("different task or seed sets")
    categories = defaultdict(list)
    for key, row in a.items():
        if row["category"] != b[key]["category"] or row["suite"] != b[key]["suite"]:
            raise ValueError("mismatched suite or category")
        categories[row["category"]].append(key)
    categories["all"] = list(a)
    result = {}
    rng = random.Random(731)
    for name, keys in categories.items():
        by_task = defaultdict(list)
        for key in keys:
            by_task[key[0]].append(int(b[key]["success"]) - int(a[key]["success"]))
        differences = [mean(values) for values in by_task.values()]
        n = len(differences)
        ci = None
        if n > 1:
            draws = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(10000))
            ci = [draws[249], draws[9749]]
        result[name] = dict(tasks=n, delta_success=mean(differences), paired_bootstrap_95=ci,
                            improved=sum(d > 0 for d in differences), worsened=sum(d < 0 for d in differences),
                            baseline=summarize([a[k] for k in keys]), candidate=summarize([b[k] for k in keys]))
        if name == "reason":
            result[name]["secondary_allow_bold"] = dict(baseline=reasoning_content([a[k] for k in keys]),
                                                       candidate=reasoning_content([b[k] for k in keys]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(load(args.baseline), load(args.candidate)), indent=2))

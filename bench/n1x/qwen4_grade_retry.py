"""Offline EvalScope judge. Only run in a sandbox with untrusted-code isolation."""
import argparse
from pathlib import Path
import subprocess
import sys
from qwen4_retry import lcb, fixtures


def grade(answer, tests):
    from evalscope.benchmarks.live_code_bench.extract_utils import extract_code_generation

    choice = answer["choices"][0]
    code = extract_code_generation(choice["message"].get("content") or "")
    if choice["finish_reason"] != "stop":
        return False, choice["finish_reason"]
    if not code.strip():
        return False, "no_fenced_solution"
    if isinstance(tests, str):
        # HumanEvalFix fixtures include their own check(entry_point) invocation.
        try:
            result = subprocess.run([sys.executable, "-I", "-S", "-"], timeout=6,
                                    input=(code + "\n" + tests).encode(),
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return None, "timeout"
        return result.returncode == 0, result.returncode or None
    verdict = lcb.judge_solution(tests, code)
    if verdict["judge_code"] == "timeout":
        return None, "timeout"
    return verdict["passed"], verdict["judge_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--suite", choices=("history", "miss", "sanity"), default="history")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for index, row, task in fixtures(args.fixtures, args.suite):
        answer = lcb.read(args.out / f"retry-{index}.json")
        seed = row.get("seed", lcb.REQUEST["seed"])
        if answer["prompt_sha256"] != row["prompt_sha256"]:
            raise ValueError("Prompt mismatch")
        if args.suite != "history" and answer["request_settings"]["seed"] != seed:
            raise ValueError("Seed mismatch")
        passed, code = grade(answer, task["tests"])
        record = dict(id=row["id"], seed=seed, tests=int(row["tests"]), model=answer["model"],
                      stop=answer["choices"][0]["finish_reason"],
                      tokens=answer["usage"]["completion_tokens"], passed=passed, judge_code=code)
        rows.append(record)
        print(record, flush=True)
    lcb.save(args.out / f"{args.suite}-grades.json", rows)
    if args.suite == "miss":
        print(dict(successes=sum(r["passed"] is True for r in rows), attempts=len(rows),
                   inconclusive=sum(r["passed"] is None for r in rows),
                   truncated=sum(r["stop"] == "length" for r in rows)))


if __name__ == "__main__":
    main()

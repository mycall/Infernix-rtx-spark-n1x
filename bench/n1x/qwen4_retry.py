"""Collect text answers for three December 5 failures and one regression control."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import qwen4_loop_livecodebench as lcb

CASES = (28, 31, 34, 27)
HISTORY = Path(__file__).with_name("20261205-qwen4-loop-livecodebench.csv")
SANITY = Path(__file__).with_name("qwen4_sanity.json")


def sanity_fixtures(folder):
    records = {name: lcb.read(folder / f"{name}.json") for name in ("fix", "lcb")}
    for slug, row in lcb.read(SANITY).items():
        source, index = slug.split("-")
        task = records[source][int(index)]
        if source == "fix":
            tests = task["test"]
            material = tests
        else:
            material = json.dumps(task["tests"], sort_keys=True)
            tests = {"inputs": [r["input"] for r in task["tests"]],
                     "outputs": [r["output"] for r in task["tests"]]}
            name = json.loads(task["metadata"]).get("func_name")
            if name:
                tests["fn_name"] = name
        if (hashlib.sha256(task["prompt"].encode()).hexdigest() != row["prompt_sha256"]
                or hashlib.sha256(material.encode()).hexdigest() != row["test_sha256"]):
            raise ValueError(f"Changed fixture {slug}")
        yield slug, dict(row, tests=1 if source == "fix" else len(tests["inputs"])), dict(
            prompt=task["prompt"], tests=tests)


def fixtures(folder, suite="history"):
    if suite == "sanity":
        yield from sanity_fixtures(folder or Path(os.environ["LOCALAPPDATA"]) / "infernix-bench/titus-v22")
        return
    folder = folder or lcb.REPO / "profiles/bench/qwen4-loop/lcb60"
    plan = lcb.read(folder / "plan.json")
    if (plan["data_revision"], plan["data_sha256"], plan["request"]) != (
            lcb.DATA_REVISION, lcb.DATA_SHA, lcb.REQUEST):
        raise ValueError("Use the original LCB60 fixtures")
    with HISTORY.open(newline="") as stream:
        history = {int(r["index"]): r for r in csv.DictReader(stream) if r["arm"] == "stock"}
    for index in CASES:
        if suite == "miss" and index != 31:
            continue
        row = history[index]
        task = lcb.read(folder / f"task-{index:02d}.json")
        tests = task["tests"]
        if (hashlib.sha256(task["prompt"].encode()).hexdigest() != row["prompt_sha256"]
                or len(tests["inputs"]) != len(tests["outputs"])
                or len(tests["inputs"]) != int(row["tests"])
                or plan["tasks"][index]["id"] != row["id"]):
            raise ValueError(f"Fixture mismatch for {index}")
        if suite == "miss":
            for seed in (42, 29, 47):
                yield f"{index}-seed-{seed}", dict(row, seed=seed), task
        else:
            yield index, row, task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--suite", choices=("history", "miss", "sanity"), default="history")
    parser.add_argument("--port", type=int, default=18013)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    for index, row, task in list(fixtures(args.fixtures, args.suite)):
        file = args.out / f"retry-{index}.json"
        if file.exists():
            raise FileExistsError(file)
        payload = dict(lcb.REQUEST, model=args.model, messages=[{"role": "user", "content": task["prompt"]}])
        if args.suite == "sanity":
            payload.update(seed=row["seed"], max_tokens=8192)
        if args.suite == "miss":
            payload.update(seed=row["seed"])
        settings = {k: v for k, v in payload.items() if k != "messages"}
        # The history subset and the seed sweep overlap on one identical request.
        # Reuse it only within this server session's fresh output directory.
        shared = args.out / f"retry-{index}-seed-{payload['seed']}.json"
        if args.suite == "history" and shared.exists():
            answer = lcb.read(shared)
            if (answer["prompt_sha256"] != row["prompt_sha256"] or
                    answer["request_settings"] != settings or answer["model"] != args.model):
                raise ValueError("Cannot reuse an answer for a different request")
            lcb.save(file, answer)
            continue
        request = Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                          data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=3600) as response:
            answer = json.load(response)
        answer.pop("timings", None)
        answer.update(prompt_sha256=row["prompt_sha256"], request_settings=settings)
        lcb.save(file, answer)
        if answer["model"] != args.model or answer["prompt_sha256"] != row["prompt_sha256"]:
            raise ValueError("Unexpected model or prompt")
        record = dict(id=row["id"], tests=int(row["tests"]), model=args.model,
                      stop=answer["choices"][0]["finish_reason"],
                      tokens=answer["usage"]["completion_tokens"])
        print(record, flush=True)


if __name__ == "__main__":
    main()

"""Run the paired Qwen4 A3B LiveCodeBench study on native Windows, with EvalScope 1.10."""

import argparse
from collections import Counter
import csv
import ctypes
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import socket
import subprocess
import time

REPO = Path(__file__).resolve().parents[2]
DATA_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
DATA_SHA = "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"
REQUEST = {
    "model": "infernix-fastq",
    "temperature": 1,
    "top_p": 0.95,
    "top_k": 20,
    "seed": 42,
    "reasoning_effort": "xhigh",
    "max_tokens": 28672,
}
DEADLINE = 900
PORT = 18753
STRATA = ("easy", "medium", "hard")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(folder, dataset):
    from evalscope.benchmarks.live_code_bench.load_utils import transform

    if digest(dataset) != DATA_SHA:
        raise ValueError(
            "Use test6.jsonl from the pinned code_generation_lite dataset revision"
        )
    with dataset.open(encoding="utf8") as stream:
        records = [json.loads(line) for line in stream]

    def key(record):
        return record["platform"] + "/" + record["question_id"]

    def rank(record):
        return hashlib.sha256(
            ("infernix-n1x-lcb60-v1/" + key(record)).encode()
        ).hexdigest()

    selected = [
        sorted((r for r in records if r["difficulty"] == d), key=rank)[:20]
        for d in STRATA
    ]
    if any(len(group) != 20 for group in selected):
        raise ValueError("Incomplete difficulty stratum")
    manifest = []
    for index, row in enumerate(
        record for group in zip(*selected, strict=True) for record in group
    ):
        task = transform(row)
        # EvalScope's registered live_code_bench chat prompt. Hidden tests only go to the judge.
        prompt = (
            "### Question:\n"
            + task["question_content"]
            + "\n\n"
            + task["format_prompt"]
            + " ### Answer: (use the provided format with backticks)\n\n"
        )
        tests = json.loads(task["evaluation_sample"])
        assert tests["inputs"] and len(tests["inputs"]) == len(tests["outputs"])
        slug = f"{index:02d}"
        save(folder / f"task-{slug}.json", {"prompt": prompt, "tests": tests})
        manifest.append(
            dict(
                index=index,
                block=index // 10,
                id=key(row),
                difficulty=row["difficulty"],
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                tests=len(tests["inputs"]),
            )
        )
    assert len({r["id"] for r in manifest}) == 60
    plan = dict(
        data_revision=DATA_REVISION,
        data_sha256=DATA_SHA,
        request=REQUEST,
        deadline_s=DEADLINE,
        threshold=0.05,
        tasks=manifest,
    )
    path = folder / "plan.json"
    if path.exists() and read(path) != plan:
        raise RuntimeError("Existing study has a different plan")
    save(path, plan)
    print("Frozen", len(manifest), "tasks, plan SHA-256", digest(path), flush=True)


def judge_child(channel, tests, solution, seconds):
    from evalscope.benchmarks.live_code_bench import testing_util

    try:
        # Upstream arms/cancels this timer around compilation and individual test cases.
        # Windows has no setitimer. The parent owns a clock and can terminate a stuck child.
        testing_util._set_alarm = lambda delay: channel.send(("timer", float(delay)))
        results, details = testing_util.run_test(
            {"input_output": json.dumps(tests)}, solution, timeout=seconds
        )
        verdicts = [int(v) for v in results]
        passed = len(verdicts) == len(tests["inputs"]) and all(v == 1 for v in verdicts)
        channel.send(
            (
                "result",
                {
                    "passed": passed,
                    "verdicts": verdicts,
                    "judge_code": details.get("error_code")
                    if isinstance(details, dict)
                    else None,
                },
            )
        )
    except Exception as error:
        channel.send(("error", repr(error)))
    finally:
        channel.close()


def judge_solution(tests, solution, seconds=6):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(target=judge_child, args=(sender, tests, solution, seconds))
    child.start()
    sender.close()
    timeout, armed = 180, False
    try:
        while receiver.poll(timeout):
            kind, value = receiver.recv()
            if kind == "result":
                return value
            if kind == "error":
                raise RuntimeError(value)
            if kind != "timer":
                raise RuntimeError(f"Unrecognized judge event {kind}")
            armed = value > 0
            timeout = value if armed else 180
        if armed:
            return {"passed": False, "verdicts": [], "judge_code": "timeout"}
        raise TimeoutError("Grader failed to start or communicate outside a test")
    finally:
        if child.is_alive():
            child.terminate()
        child.join(timeout=15)
        receiver.close()


def selfcheck():
    examples = [
        (
            {"inputs": ["2\n", "3\n"], "outputs": ["4\n", "6\n"]},
            "print(2 * int(input()))",
            True,
        ),
        (
            {"inputs": ["2", "3"], "outputs": ["4", "6"], "fn_name": "twice"},
            "class Solution:\n def twice(self, x): return 2*x",
            True,
        ),
        ({"inputs": ["2"], "outputs": ["4"]}, "print(3)", False),
        ({"inputs": ["2"], "outputs": ["4"]}, "while True: pass", False),
    ]
    for tests, code, expected in examples:
        result = judge_solution(tests, code, 2)
        if result["passed"] != expected or (
            "while True" in code and result["judge_code"] != "timeout"
        ):
            raise RuntimeError(f"Grader self-check failed: {result}")
        print(result, flush=True)


def saver_flag():
    status = (ctypes.c_ubyte * 12)()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        raise OSError("GetSystemPowerStatus failed")
    return status[3]


def score_file(folder, index, arm):
    return folder / f"answer-{index:02d}-{arm}.json"


def generate(folder, executable, adapter):
    import requests

    subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-Command",
            "$builds = Get-Process -Name ninja,nvcc,cl,link -ErrorAction SilentlyContinue; "
            "if ($builds) { $builds | Wait-Process -ErrorAction SilentlyContinue }; exit 0",
        ],
        check=True,
    )
    plan = read(folder / "plan.json")
    builds = {"exe": digest(executable), "adapter": digest(adapter)}
    signature = folder / "binary.json"
    if signature.exists() and read(signature) != builds:
        raise ValueError("Refusing to mix builds or overlays in one study")
    save(signature, builds)
    env = dict(
        os.environ,
        PATH=str(REPO / "build-win-arm64/apps") + os.pathsep + os.environ["PATH"],
    )
    for block in range(6):
        tasks = [r for r in plan["tasks"] if r["block"] == block]
        order = ("stock", "trained") if block % 2 == 0 else ("trained", "stock")
        for arm in order:
            pending = [
                r for r in tasks if not score_file(folder, r["index"], arm).exists()
            ]
            if not pending:
                continue
            port = PORT + 2 * block + int(arm == "trained")
            url = f"http://127.0.0.1:{port}"
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    raise RuntimeError(f"Port {port} already has a listener")
            argv = [
                "pwsh",
                "-NoProfile",
                "-File",
                str(REPO / "tools/run_qwen4_35b.ps1"),
                "-Executable",
                str(executable),
                "-Port",
                str(port),
                "-Backend",
                "dflash2",
            ]
            if arm == "trained":
                argv += ["-LoopAdapter", str(adapter), "-LoopPasses", "3"]
            with (folder / f"server-{block}-{arm}.log").open("ab") as log:
                proc = subprocess.Popen(
                    argv,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                try:
                    start = time.monotonic()
                    while True:
                        try:
                            if requests.get(url + "/health", timeout=2).ok:
                                break
                        except (requests.ConnectionError, requests.Timeout):
                            pass
                        if proc.poll() is not None or time.monotonic() - start > 300:
                            raise RuntimeError(
                                f"Server startup failed for block {block} {arm}"
                            )
                        try:
                            proc.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            pass
                    for row in pending:
                        task = read(folder / f"task-{row['index']:02d}.json")
                        if (
                            hashlib.sha256(task["prompt"].encode()).hexdigest()
                            != row["prompt_sha256"]
                        ):
                            raise ValueError("Prompt does not match frozen manifest")
                        dest = score_file(folder, row["index"], arm)
                        marker = dest.with_suffix(".started")
                        if marker.exists():
                            raise RuntimeError(
                                f"Unfinished transport attempt requires inspection: {marker}"
                            )
                        if saver_flag() != 0:
                            raise RuntimeError(
                                "Power-saver state changed before a request"
                            )
                        payload = dict(
                            REQUEST,
                            messages=[{"role": "user", "content": task["prompt"]}],
                        )
                        save(marker, {"started_unix": time.time(), "id": row["id"]})
                        tick = time.monotonic()
                        try:
                            response = requests.post(
                                url + "/v1/chat/completions",
                                json=payload,
                                timeout=(10, DEADLINE),
                            )
                            response.raise_for_status()
                            result = response.json()
                            result["elapsed_s"] = time.monotonic() - tick
                        except requests.Timeout:
                            result = {
                                "elapsed_s": time.monotonic() - tick,
                                "deadline_exceeded": True,
                            }
                        result.update(
                            id=row["id"], arm=arm, power_saver_after=saver_flag()
                        )
                        save(dest, result)
                        marker.unlink()
                        if result["power_saver_after"] != 0:
                            raise RuntimeError(
                                f"Power-saver state changed during {row['id']}"
                            )
                        print(
                            f"{block + 1}/6 {arm} {row['id']} {result['elapsed_s']:.1f}s",
                            flush=True,
                        )
                finally:
                    if proc.poll() is None:
                        subprocess.run(
                            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                            capture_output=True,
                        )
                    proc.wait(timeout=30)


def grade(folder):
    from evalscope.benchmarks.live_code_bench.extract_utils import (
        extract_code_generation,
    )

    plan = read(folder / "plan.json")
    results = []
    for row in plan["tasks"]:
        task = read(folder / f"task-{row['index']:02d}.json")
        for arm in ("stock", "trained"):
            answer = read(score_file(folder, row["index"], arm))
            path = folder / f"grade-{row['index']:02d}-{arm}.json"
            if not path.exists():
                choice = next(iter(answer.get("choices", [])), {})
                stop = choice.get("finish_reason", "deadline")
                code = extract_code_generation(
                    choice.get("message", {}).get("content") or ""
                )
                elapsed = answer["elapsed_s"]
                if stop == "stop" and elapsed <= DEADLINE and code.strip():
                    verdict = judge_solution(task["tests"], code)
                else:
                    verdict = {
                        "passed": False,
                        "judge_code": "deadline"
                        if elapsed > DEADLINE
                        else stop
                        if stop != "stop"
                        else "no_fenced_solution",
                    }
                record = dict(
                    row,
                    arm=arm,
                    passed=verdict["passed"],
                    stop=stop,
                    seconds=elapsed,
                    tokens=answer.get("usage", {}).get("completion_tokens"),
                    judge_code=verdict["judge_code"],
                )
                save(path, record)
            results.append(read(path))
    return results


def summarize(folder, results):
    if len(results) != 120:
        raise ValueError("A complete study requires 120 grades")
    with (folder / "results.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for difficulty in (*STRATA, "all"):
        rows = [
            r for r in results if difficulty == "all" or r["difficulty"] == difficulty
        ]
        pairs = {(r["id"], r["arm"]): r["passed"] for r in rows}
        ids = sorted({r["id"] for r in rows})
        counts = Counter((pairs[i, "stock"], pairs[i, "trained"]) for i in ids)
        wins, losses = counts[False, True], counts[True, False]
        n = wins + losses
        p = min(
            1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
        )
        print(
            difficulty,
            "both",
            counts[True, True],
            "neither",
            counts[False, False],
            "rescues",
            wins,
            "losses",
            losses,
            "exact paired p",
            p,
        )
        for arm in ("stock", "trained"):
            subset = [r for r in rows if r["arm"] == arm]
            print(
                arm,
                sum(r["passed"] for r in subset),
                "/",
                len(subset),
                "request seconds",
                round(sum(r["seconds"] for r in subset), 2),
                "output tokens",
                sum(r["tokens"] or 0 for r in subset),
                "finishes",
                dict(Counter(r["stop"] for r in subset)),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "selfcheck", "generate", "grade"])
    parser.add_argument(
        "--out", type=Path, default=REPO / "profiles/bench/qwen4-loop/lcb60"
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument(
        "--exe", type=Path, default=REPO / "build-win-arm64/apps/infernix-serve.exe"
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path.home()
        / "models/Looped-Qwen4-35B-A3B/Qwen4-35B-A3B-step40-loop.infernix",
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.action == "prepare":
        prepare(args.out, args.data or args.out / "test6.jsonl")
    elif args.action == "selfcheck":
        selfcheck()
    elif args.action == "generate":
        generate(args.out, args.exe.resolve(), args.adapter.resolve())
    else:
        summarize(args.out, grade(args.out))


if __name__ == "__main__":
    main()

"""Paired, synthetic Qwen4 tasks. Never run model-generated code or tool arguments."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

SOURCE = Path(__file__).with_name("qwen4_tasks.json")
SPEC = json.loads(SOURCE.read_text(encoding="utf8"))
LANGUAGES = {"ps": "PowerShell 7", "cs": "C# with System, Collections.Generic and Linq", "rs": "Rust 2021"}
TOOL = {"type": "function", "function": {"name": "stock", "description": "Look up a stock level.",
        "parameters": {"type": "object", "properties": {"sku": {"type": "string"}, "region": {"type": "string"}},
                       "required": ["sku", "region"], "additionalProperties": False}}}


def tasks():
    for language, snippets in SPEC["code"].items():
        for n, (code, answer) in enumerate(snippets, 1):
            prompt = f"What does this {LANGUAGES[language]} snippet print? Return only its output.\n{code}"
            yield f"{language}{n}", "code-tracing", prompt, answer, None
    for category in ("reason", "language"):
        for n, (question, answer) in enumerate(SPEC[category], 1):
            yield f"{category}{n}", category, question + "\nReturn only the answer.", answer, None
    for n, (sku, region, value) in enumerate(SPEC["tool"], 1):
        prompt = f"Use stock once for SKU {sku} in region {region}. Return only the count in digits."
        yield f"tool{n}", "tool", prompt, str(value), dict(sku=sku, region=region)
    for n, (count, position) in enumerate(SPEC["retrieval"], 1):
        def field(index, tag):
            return hashlib.sha256(f"{tag}/{n}/{index}".encode()).hexdigest()[:8]
        ledger = [f"{field(i, 'sku')} {field(i, 'lot')}" for i in range(count)]
        key, answer = ledger[position].split()
        prompt = "\n".join(["The columns are item and lot.", *ledger, f"Return only the lot for item {key}."])
        yield f"retrieve{n}", "retrieve", prompt, answer, None


def request(url, body=None):
    query = Request(url, data=json.dumps(body).encode() if body else None,
                    headers={"Content-Type": "application/json"})
    with urlopen(query, timeout=300) as response:
        return json.load(response)


def evaluate(root, model, task, seed):
    name, category, prompt, answer, expected = task
    messages = [{"role": "user", "content": prompt}]
    details = dict(task=name, category=category, seed=seed, model=model, success=False, invalid_call=False,
                   truncated=False, completion_tokens=0, prompt_tokens=[], retries=0)
    for turn in range(2 if expected else 1):
        body = dict(SPEC["request"], model=model, seed=seed, messages=messages)
        if expected:
            body["tools"] = [TOOL]
            if not turn:
                body["tool_choice"] = "required"
        data = request(root + "/v1/chat/completions", body)
        if data["model"] != model:
            raise ValueError("unexpected response model")
        details["completion_tokens"] += data["usage"]["completion_tokens"]
        details["prompt_tokens"].append(data["usage"]["prompt_tokens"])
        choice = data["choices"][0]
        message = choice["message"]
        calls = message.get("tool_calls") or []
        if choice["finish_reason"] == "length":
            details["truncated"] = True
            break
        if expected and not turn:
            try:
                call, = calls
                fn = call["function"]
                if fn["name"] != "stock" or json.loads(fn["arguments"]) != expected or not call["id"]:
                    raise ValueError("unexpected call")
            except (KeyError, ValueError, TypeError):
                details["invalid_call"] = True
                break
            messages.extend([message, {"role": "tool", "tool_call_id": call["id"],
                                       "content": json.dumps(dict(count=int(answer)))}])
        else:
            details["invalid_call"] = bool(calls)
            final = (message.get("content") or "").strip()
            details["success"] = not calls and final == answer
            if category == "reason":
                details["final_answer"] = final
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", choices=("pilot", "held-out"), default="pilot")
    args = parser.parse_args()
    if urlparse(args.root).hostname != "127.0.0.1":
        parser.error("use the isolated loopback server")
    live, = request(args.root + "/v1/models")["data"]
    expected_type = "nvfp4_mul" if args.model == "infernix-fastq" else "fp8_e4m3fn_b128"
    if live["id"] != args.model or live["meta"]["ftype"] != expected_type or live["max_model_len"] < SPEC["context"]:
        parser.error("unexpected model, format or context")
    items = {row[0]: row for row in tasks()}
    selected = SPEC["pilot"] if args.suite == "pilot" else [k for k in items if k not in SPEC["pilot"]]
    with args.out.open("x", encoding="utf8") as stream:
        for seed in SPEC["seeds"]:
            for key in selected:
                row = evaluate(args.root, args.model, items[key], seed)
                row.update(version=SPEC["version"], suite=args.suite)
                print(json.dumps(row), file=stream, flush=True)


if __name__ == "__main__":
    main()

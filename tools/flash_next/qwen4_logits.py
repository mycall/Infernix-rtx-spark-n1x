"""Score frozen token sequences with the native real-model test and compare FP32 dumps."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from tools.artifact.reader import Artifact
from tools.flash_next.ngram_p12 import Volume
from tools.flash_next.strata_compare import infernix_rows, log_softmax

PROBES = Path(__file__).resolve().parents[2] / "bench/n1x/qwen4-probes.json"


def score(tokens, candidate, reference=None):
    if candidate.shape[0] != len(tokens) or len(tokens) < 2 or not 0 <= min(tokens) <= max(tokens) < candidate.shape[1]:
        raise ValueError("token ids or row count disagree with logits")
    if reference is not None and reference.shape != candidate.shape:
        raise ValueError("mismatched logit shapes")
    nll, margins, kl, diff = [], [], [], []
    hits = 0
    changed = 0
    first_word = None
    for i, row in enumerate(candidate):
        if not np.isfinite(row).all():
            raise ValueError(f"nonfinite candidate logits at {i}")
        lp = log_softmax(row)
        if i + 1 < len(tokens):
            nll.append(-lp[tokens[i + 1]])
            hits += int(lp.argmax() == tokens[i + 1])
        second, first = np.partition(lp, -2)[-2:]
        margins.append(first - second)
        if reference is not None:
            if not np.isfinite(reference[i]).all():
                raise ValueError(f"nonfinite reference logits at {i}")
            ref = log_softmax(reference[i])
            kl.append(float((np.exp(ref) * (ref - lp)).sum()))
            if lp.argmax() != ref.argmax():
                diff.append(i)
            different = row.view(np.uint32) != reference[i].view(np.uint32)
            if first_word is None and different.any():
                first_word = [i, int(different.argmax())]
            changed += int(np.count_nonzero(different))
    result = dict(positions=len(tokens), next_tokens=len(nll), next_token_hits=hits,
                  next_token_accuracy=hits / len(nll), ppl=math.exp(np.mean(nll)),
                  min_margin=float(min(margins)), min_margin_position=int(np.argmin(margins)))
    if reference is not None:
        result.update(kl_mean=float(np.mean(kl)), kl_max=max(kl), top1_agreement=1 - len(diff) / len(tokens),
                      first_top1_difference=diff[0] if diff else None, different_fp32_words=changed,
                      first_word_difference=first_word)
    return result


def compare_oracle(native, oracle, probes):
    """Compare stored full-vocabulary rows without loading the model a second time."""
    report = json.loads((native / "scores.json").read_text())
    if report["probes"] != probes:
        raise ValueError("native run used different probes")
    results = {}
    for case in probes["cases"]:
        name, tokens = case["id"], case["tokens"]
        with np.load(oracle / f"ref-{name}.npz") as data:
            if not np.array_equal(data["tokens"], tokens):
                raise ValueError(f"{name}: reference token ids differ")
            ref = data["logits"]
        candidate = infernix_rows(native / (name + ".bin"))
        if ref.dtype != np.float32 or ref.shape != (len(tokens), 248320):
            raise ValueError(f"{name}: expected full Qwen4 35B FP32 logits")
        results[name] = dict(reference=score(tokens, ref), candidate=score(tokens, candidate, ref))
    return dict(artifact=report["artifact"], volume=report["volume"], scores=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--ngram", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare-to-oracle", type=Path,
                        help="compare an existing --out with reference.py ref-CASE.npz files, without inference")
    parser.add_argument("--exe", type=Path, default=Path("build-win-arm64-fp8/tests/infernix_qwen4_exp_forward_real_test.exe"))
    parser.add_argument("--reference", type=Path, help="earlier run directory with the same probes")
    parser.add_argument("--exact", action="store_true", help="require identical FP32 words, e.g. raw BF16 vs P12")
    args = parser.parse_args()
    if args.exact and not args.reference:
        parser.error("--exact requires --reference")
    probes = json.loads(PROBES.read_text())
    if args.compare_to_oracle:
        if args.artifact or args.ngram or args.reference:
            parser.error("use only --out and --compare-to-oracle to compare existing dumps")
        print(json.dumps(compare_oracle(args.out, args.compare_to_oracle, probes), indent=2, allow_nan=False))
        return
    if not args.artifact or not args.ngram:
        parser.error("a native run requires --artifact and --ngram")
    volume = Volume(args.ngram)
    with Artifact(args.artifact) as model:
        bank = model.directory.bindings["text/layers/0/moe/experts"]
        config = model.directory.components["text"]["config"]
        if config["hidden_size"] != 2048 or config["num_hidden_layers"] != 40:
            raise ValueError("expected Qwen4 35B")
        report = dict(artifact=model.artifact_id.hex(), experts=model.object(bank["object"]).format,
                      volume=volume.volume_id.hex(), table=volume.format, probes=probes, scores={})
    if args.reference:
        baseline = json.loads((args.reference / "scores.json").read_text())
        if baseline["probes"] != probes:
            raise ValueError("reference used different probes")
        report["reference"] = {k: baseline[k] for k in ("artifact", "volume")}
    args.out.mkdir()
    command = [str(args.exe), "--device-experts"]
    for case in probes["cases"]:
        command.extend([",".join(map(str, case["tokens"])), "--dump-logits", str(args.out / (case["id"] + ".bin"))])
    env = dict(os.environ, INFERNIX_QWEN4_ARTIFACT=str(args.artifact), INFERNIX_QWEN4_NGRAM=str(args.ngram))
    subprocess.run(command, env=env, check=True)
    for case in probes["cases"]:
        file = case["id"] + ".bin"
        ref = infernix_rows(args.reference / file) if args.reference else None
        logits = infernix_rows(args.out / file)
        if logits.shape[1] != config["vocab_size"]:
            raise ValueError("incomplete vocabulary")
        report["scores"][case["id"]] = score(case["tokens"], logits, ref)
    (args.out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.exact and any(s["different_fp32_words"] for s in report["scores"].values()):
        raise SystemExit("word mismatch against reference")


if __name__ == "__main__":
    main()

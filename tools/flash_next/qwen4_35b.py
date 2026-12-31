"""Prepare the pinned Qwen4-35B-A3B FP8 profile. No inference or network access."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PINS = json.loads(Path(__file__).with_name("qwen4_35b_sources.json").read_text(encoding="utf8"))
NAME = "Qwen4-35B-A3B-FP8-N1X"
ROWS = 160_003_584


def digest(path, expected=None):
    size = path.stat().st_size
    with path.open("rb") as stream:
        if expected and len(expected) == 40:  # Git blob id for small Hub files
            h = hashlib.sha1(f"blob {size}\0".encode())
            h.update(stream.read())
        else:
            h = hashlib.file_digest(stream, "sha256")
    if expected and h.hexdigest() != expected:
        raise ValueError(f"{path}: differs from pinned source {expected}")
    return h.hexdigest()


def check_source(root, kind):
    pin = PINS[kind]
    for name, (size, _) in pin["files"].items():
        if (root / name).stat().st_size != size:
            raise ValueError(f"{root / name}: expected {size} bytes")
    for name, (_, expected) in pin["files"].items():
        digest(root / name, expected)
    if kind != "draft":
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        shards = {v for k, v in index.items() if kind == "target" or ".ple.ple_embedding." in k}
        if shards != {k for k in pin["files"] if k.endswith(".safetensors")}:
            raise ValueError("tensor index and pinned shards disagree")
    return pin


def describe(path):
    return dict(file=path.name, bytes=path.stat().st_size, sha256=digest(path))


def describe_artifact(path):
    from tools.artifact.reader import Artifact

    with Artifact(path) as artifact:
        parts = []
        for i, file in enumerate(artifact.directory.files):
            artifact.read_range(sum(p.payload_bytes for p in artifact.directory.files[:i]), 1)
            parts.append(describe(path if i == 0 else path.parent / file.path))
        return dict(id=artifact.artifact_id.hex(), parts=parts)


def validate_table_pair(target, bf16):
    from tools.convert import qwen4_exp as q
    from tools.convert.sources.safetensors import SafetensorsSource

    with SafetensorsSource(target) as fp, SafetensorsSource(bf16) as raw:
        config = q.text_config(fp.config, mtp=False)
        other = q.text_config(raw.config, mtp=False)
        if q.ngram_config(config) != q.ngram_config(other) or any(
            config[k] != other[k] for k in ("ple_layer_ids", "ple_embed_dim", "split_ngram_parts")
        ):
            raise ValueError("the Engram domains differ")
        prefix = f"model.language_model.layers.{config['ple_layer_ids'][0] - 1}."
        for store in (fp, raw):
            for name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                store.describe(prefix + "ple.ple_embedding." + name)
            if q._check_ngram_buffers(store, prefix, config, 0) != ROWS:
                raise ValueError("incorrect Engram row count")
        if q.NgramTable(fp, prefix, config, ROWS).bf16 or not q.NgramTable(raw, prefix, config, ROWS).bf16:
            raise ValueError("expected separate official FP8 and BF16 tables")


def run(module, *args):
    command = [sys.executable, "-m", module, *map(str, args)]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


def convert(args, stage, sources):
    from tools.artifact.reader import Artifact
    from tools.flash_next.ngram_p12 import Volume, packed_volume_id

    model = stage / (NAME + ".infernix")
    table = stage / (NAME + ".ngram")
    report = stage / "verification.json"
    common = ["--model", args.target, "--device", "cpu", "--workers", args.workers]
    run("tools.convert", *common, "--components", "text,vision,mtp", "--recipe", "qwen4_35b_a3b_fp8",
        "--proposal", "--screen-heads", "--name", NAME, "--out", model, "--ngram-out", table)
    run("tools.flash_next.verify_artifact", "--model", args.target, "--artifact", model,
        "--ngram", table, "--ngram-rows", "all", "--report", report, "--qwen4-fp8")
    verification = json.loads(report.read_text())
    if verification["experts"] != 10240 or verification["ngram_rows_checked"] != ROWS:
        raise ValueError("incomplete FP8 verification")
    verification["source_revision"] = sources["target"]["revision"]
    report.write_text(json.dumps(verification, indent=2) + "\n", encoding="utf8")
    target = describe_artifact(model)
    target["conversion"] = describe(Path(str(model) + ".conversion.json"))
    with Artifact(model) as artifact:
        official_id = artifact.directory.components["text"]["config"]["ngram_table"]["volume_id"]
    volume = Volume(table)
    if volume.volume_id.hex() != official_id or volume.tag not in (0, 1) or volume.row_bytes != 128:
        raise ValueError("FP8 table identity mismatch")
    tables = {"FP8": dict(describe(table), id=official_id)}
    if args.bf16:
        validate_table_pair(args.target, args.bf16)
        raw = stage / "raw-bf16.ngram"
        packed = stage / "bf16-p12.ngram"
        raw_args = ["--model", args.bf16, "--out", raw]
        pack_args = ["--source", raw, "--source-width", 128, "--out", packed]
        for module, params in (("tools.flash_next.ngram_bf16", raw_args), ("tools.flash_next.ngram_p12", pack_args)):
            run(module, *params)
            run(module, *params, "--verify", "--rows", "all")
        original, p12 = Volume(raw), Volume(packed)
        if p12.volume_id != packed_volume_id(original.volume_id) or p12.rows != ROWS or p12.tag != 6:
            raise ValueError("P12 source identity mismatch")
        if original.rows != ROWS or original.row_bytes != 256 or original.tag not in (0, 3):
            raise ValueError("BF16 source geometry mismatch")
        tables["BF16"] = dict(describe(raw), id=original.volume_id.hex(), verified_rows=ROWS)
        tables["P12"] = dict(describe(packed), id=p12.volume_id.hex(), verified_rows=ROWS)
    draft = None
    if args.draft:
        companion = stage / "dflash2.infernix"
        run("tools.convert", *common, "--components", "dflash2", "--source", f"dflash2={args.draft}",
            "--recipe", "qwen4_35b_a3b_dflash2", "--name", "Qwen4-35B-A3B-DFlash2", "--out", companion)
        from tools.flash_next.verify_artifact import verify_companion

        result = verify_companion(args.target, args.draft, companion)
        checked = stage / "dflash2-verification.json"
        checked.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        draft = dict(describe_artifact(companion), verification=describe(checked))
    manifest = dict(profile=NAME, sources=sources, target=target, tables=tables, mtp="bundled",
                    dflash2=draft, verification=describe(report))
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "draft", "bf16", "out"):
        parser.add_argument("--" + name, type=Path, required=name in ("target", "out"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("select Python 3.11")
    import numpy
    import torch
    import tools.convert.__main__  # check CLI imports before reading the weights

    print(sys.version, "torch", torch.__version__, "numpy", numpy.__version__)
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("give a fresh output directory under an existing parent")
    required = 65_000_000_000 + (77_000_000_000 if args.bf16 else 0)
    if shutil.disk_usage(args.out.parent).free < required:
        parser.error(f"need at least {required} bytes free for staging and outputs")
    roots = {k: getattr(args, k) for k in PINS if getattr(args, k)}
    for kind, root in roots.items():
        pin = PINS[kind]
        missing = [name for name, (size, _) in pin["files"].items()
                   if not (root / name).is_file() or (root / name).stat().st_size != size]
        print(kind, root, pin["revision"], "missing or incomplete:", missing)
    print(f"output {args.out}, CPU workers {args.workers}, required bytes {required}")
    if args.dry_run:
        return
    sources = {k: check_source(root, k) for k, root in roots.items()}
    os.environ["OMP_NUM_THREADS"] = str(max(1, min(4, (os.cpu_count() or 1) // args.workers)))
    stage = Path(tempfile.mkdtemp(prefix=args.out.name + ".staging-", dir=args.out.parent))
    print("staging", stage, flush=True)
    convert(args, stage, sources)
    stage.rename(args.out)


if __name__ == "__main__":
    main()

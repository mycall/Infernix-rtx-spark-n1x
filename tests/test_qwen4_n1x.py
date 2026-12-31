"""Native launcher contract. Run with Python 3.11 and PowerShell 7."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(not shutil.which("pwsh"), reason="PowerShell 7 required")
ROOT = Path(__file__).resolve().parents[1]


def test_download_status_counts_partial_shards_once(tmp_path):
    from tools.flash_next.qwen4_35b import PINS

    target = tmp_path / "Qwen4-35B-A3B-FP8"
    cache = target / ".cache/huggingface/download"
    cache.mkdir(parents=True)
    entries = PINS["target"]["files"]
    size, config_hash = entries["config.json"]
    (target / "config.json").write_bytes(bytes(size))
    shard = entries["model-00001-of-00033.safetensors"][1]
    active = cache / f"key.{shard}.abcdef12.incomplete"
    (cache / f"key.{shard}.incomplete").write_bytes(bytes(12))
    (cache / f"key.{config_hash}.incomplete").write_bytes(bytes(24))
    (cache / f"key.{'0' * 64}.incomplete").write_bytes(bytes(48))
    total = sum(entry[0] for entry in entries.values())
    for length in (32, 8 * 1024 * 1024):
        with active.open("wb") as stream:
            stream.truncate(length)
        report = json.loads(subprocess.check_output([
            "pwsh", "-NoProfile", "-Command",
            "& ./tools/get_qwen4_fp8.ps1 -Directory $env:TEST_MODELS -Status -Source target | ConvertTo-Json",
        ], cwd=ROOT, env=dict(os.environ, TEST_MODELS=str(tmp_path))))
        assert report["CompleteBytes"] == size
        assert report["PartialFiles"] == 1 and report["PartialBytes"] == length
        assert report["ObservedBytes"] == size + length
        assert report["RemainingBytes"] == total - size - length
        assert report["DonePercent"] == round(100 * (size + length) / total, 3)


def launch(folder, *args, script="run_qwen4_35b", fail=False):
    result = subprocess.run(["pwsh", "-NoProfile", "-File", ROOT / "tools" / (script + ".ps1"),
                             "-Executable", sys.executable, "-ModelDirectory", folder, *args],
                            capture_output=True, text=True)
    if fail:
        assert result.returncode != 0
        return result.stderr
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("flash", [False, True])
def test_legacy_profiles(tmp_path, flash):
    # The launcher gives its first file to the selected process. A Python probe in
    # place of that file sees the exact child arguments and environment.
    stem = ("Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16" if flash
            else "Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix")
    model = tmp_path / (stem + ".infernix")
    model.write_text("import os,json,sys;print(json.dumps([sys.argv,os.environ['INFERNIX_DRAFT_EXPERT_PRUNE']]))")
    if flash:
        for i in (1, 2):
            Path(str(model) + f".part-{i:04}").touch()
    volume = ("Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix.ngram" if flash
              else "Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram")
    (tmp_path / volume).touch()
    draft = tmp_path / "draft.infernix"
    draft.touch()
    extra = ["-NgramPath", tmp_path / volume] if flash else []
    args, prune = launch(tmp_path, "-DraftPath", draft, *extra, script="run_qwen38_fn" if flash else "run_qwen4_35b")
    assert args[0] == str(model)
    assert prune == "0.10" and "--expert-a4-activations" in args
    for key, value in {"--spec": "dflash2", "--draft-model": str(draft), "--port": "18002",
                       "--model-id": "infernix-fastq", "--kv-dtype": "k8v4" if flash else "int8",
                       "--kv-capacity": "524288" if flash else "1048576",
                       "--max-concurrency": "4" if flash else "8"}.items():
        assert args[args.index(key) + 1] == value


def test_fp8_manifest_and_profiles(tmp_path):
    from tools.flash_next.qwen4_35b import NAME, PINS

    def record(name, identity, offset):
        data = bytes(offset) + bytes.fromhex(identity) + b"fixture"
        (tmp_path / name).write_bytes(data)
        return dict(file=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    identity = "ab" * 16
    parts = [record("model.infernix", identity, 16), record("model.infernix.part-0001", identity, 16)]
    tables = {k: dict(record(k + ".ngram", v, 44), id=v) for k, v in [("FP8", "cd" * 16), ("P12", "ef" * 16)]}
    manifest = dict(profile=NAME, sources=PINS, target=dict(id=identity, parts=parts), tables=tables,
                    dflash2=dict(id=identity, parts=[record("draft.infernix", identity, 16)]))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    cmd = ["-Variant", "FP8", "-DryRun"]
    plan = launch(tmp_path, *cmd)
    args = plan["arguments"]
    assert plan["draftPrune"] == "0" and plan["backend"] == "plain"
    assert not {"--expert-a4-activations", "--spec", "--draft-model", "--a8-activations"} & set(args)
    for key, value in {"--max-context": "32768", "--kv-capacity": "32768", "--max-concurrency": "1",
                       "--port": "18012", "--kv-dtype": "bf16", "--reasoning-effort": "high",
                       "--expert-state": "off", "--reasoning-loop": "off"}.items():
        assert args[args.index(key) + 1] == value
    alt = launch(tmp_path, *cmd, "-Table", "P12", "-Backend", "dflash2", "-Context", "8192")
    assert alt["volume"] == tables["P12"]["id"] and "--draft-model" in alt["arguments"]
    assert "8192" in alt["arguments"]
    assert "--lossless" in launch(tmp_path, *cmd, "-Lossless")["arguments"]
    assert "--reproducible" in launch(tmp_path, *cmd, "-Reproducible")["arguments"]
    assert "plain" in launch(tmp_path, *cmd, "-Backend", "mtp", "-Lossless", fail=True)
    assert "LoopCD" in launch(tmp_path, *cmd, "-LoopCD", fail=True)
    (tmp_path / "FP8.ngram").write_bytes((tmp_path / "P12.ngram").read_bytes())
    assert "Identity mismatch" in launch(tmp_path, *cmd, fail=True)
    (tmp_path / parts[1]["file"]).unlink()
    assert "part-0001" in launch(tmp_path, *cmd, "-Table", "P12", fail=True)

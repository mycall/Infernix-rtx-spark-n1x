"""A3B adapter source identity and published v1 -> v3 numerical representation."""

import hashlib
import json
from math import prod
import os
from pathlib import Path
import shutil
import struct

import numpy as np
import pytest
from safetensors.numpy import save_file
from safetensors.torch import load_file

from tools.artifact.reader import Artifact
from tools.convert.__main__ import main
from tools.convert.qwen4_exp_loop import build_companion
from tools.convert.sources.safetensors import SafetensorsSource


def test_flash_next_adapter_rejected(tmp_path):
    path = tmp_path / "flash-next.safetensors"
    save_file({"workspace_entry.norm_a.weight": np.zeros((4, 2560), dtype="float32")}, path)
    path.with_suffix(".json").write_text(json.dumps({
        "format": "looped-qwen4-exp-v1", "version": 1, "step": 40,
        "loop_config": {"core_start": 16, "core_end": 32},
    }))
    target = {"architectures": ["Qwen4ExpForCausalLM"], "hc_count": 4, "hidden_size": 2048,
              "num_hidden_layers": 40, "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10}
    with SafetensorsSource(path) as source, pytest.raises(ValueError, match="core_start"):
        build_companion(target, source)


@pytest.fixture
def release():
    source = os.environ.get("INFERNIX_QWEN4_LOOP_CHECKPOINT")
    target = os.environ.get("INFERNIX_QWEN4_LOOP_TARGET")
    if not (source and target):
        pytest.skip("set INFERNIX_QWEN4_LOOP_CHECKPOINT and INFERNIX_QWEN4_LOOP_TARGET for the real adapter")
    return Path(source), Path(target)


def test_release_overlay_matches_author_weights(tmp_path, release):
    source, target = release
    out = tmp_path / "loop.infernix"
    main(["--model", str(target), "--components", "loop", "--source", f"loop={source}",
          "--recipe", "loop_adapter", "--device", "cpu", "--out", str(out)])
    values = load_file(str(source))
    roles = {
        "loop/entry": ("workspace_entry", {
            "state_norm": "norm_s.weight", "anchor_norm": "norm_a.weight", "down": "entry_a", "up": "entry_b",
            "state_gate": "g_state_base", "mix_gate": "g_mix_base", "state_gate_pass": "g_state_pass",
            "mix_gate_pass": "g_mix_pass", "state_gate_remaining": "g_state_rem", "mix_gate_remaining": "g_mix_rem",
        }),
    }
    for layer in (15, 19, 23, 27):
        roles[f"loop/layers/{layer}/mixer"] = (f"cross_pass_mixers.{layer}", {
            "norm": "norm.weight", "down": "mix_a", "up": "mix_b", "kappa": "delta_kappa", "gamma": "gamma",
            "kappa_pass": "dkappa_pass", "gamma_pass": "gamma_pass",
            "kappa_remaining": "dkappa_rem", "gamma_remaining": "gamma_rem",
        })
    with Artifact(out) as art:
        assert set(art.directory.components) == {"loop"}
        assert art.directory.components["loop"]["target"] == "text"
        assert len(art.directory.bindings) == len(art.objects) == 46
        assert sum(prod(obj.shape) for obj in art.objects) == sum(
            v.numel() for k, v in values.items() if not k.startswith("layers."))
        for group, (stem, fields) in roles.items():
            for role, field in fields.items():
                obj = art.directory.bindings[f"{group}/{role}"]["object"]
                expected = values[f"{stem}.{field}"].float().numpy()
                if field.endswith(".weight"):
                    expected = (expected.astype(np.float64) + 1).astype(np.float32)
                assert art.object(obj).format == "fp32"
                assert art.read_object(obj) == expected.tobytes(), (group, role)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("layers.28.linear_attn.in_proj_a.lora_b", 0.125, "nonzero projection"),
    ("workspace_entry.g_state_pass", float("nan"), "non-finite"),
    ("workspace_entry.g_mix_base", 1.25, "published SHA-256"),
])
def test_release_incompatible_parameters_refused(tmp_path, release, field, value, error):
    source, target = release
    metadata = json.loads(source.with_suffix(".json").read_bytes())
    if field.endswith(".lora_b") and metadata.get("step") != 40:
        pytest.skip("this release contains no LoRA projections")
    path = tmp_path / source.name
    shutil.copyfile(source, path)
    with SafetensorsSource(path) as store:
        offset = store.describe(field).offset
    with path.open("r+b") as stream:
        stream.seek(offset)
        stream.write(struct.pack("<f", value))
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if "step" in metadata:
        metadata["sha256"] = digest
        path.with_suffix(".json").write_text(json.dumps(metadata))
    else:
        shutil.copyfile(source.with_suffix(".json"), path.with_suffix(".json"))
        error = "SHA-256 differs"
    with Artifact(target) as base, SafetensorsSource(path) as store, pytest.raises(ValueError, match=error):
        build_companion(base.directory.components["text"]["config"], store)

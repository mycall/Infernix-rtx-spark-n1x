"""Convert the trained Qwen4-35B-A3B loop to a standalone FP32 component."""

from __future__ import annotations

import hashlib
import json
from math import prod

import torch

from .model import Model, Parameter
from .sources.logical import array_source
from .sources.safetensors import SafetensorsSource


MIXER_LAYERS = (15, 19, 23, 27)
CORE = (12, 28)
STEP40_SHA256 = "ba5ee7d8219bcbca4ae50aa15405a8ff9cdf52abfd52511e089ec7565721e20f"
V22_SHA256 = "c1c81ce74de1d82389cdc172cbd4ff01404f2877853b45532389dcbdbb0f54cc"
RAPID_SHA256 = "98d3d91d09a6b299be86755f19b9bbc235473a87616a78cc8c0eaa22b258b240"
RAPID_METADATA_SHA256 = "6386e7d75d31d2b2053e13c0a7d5d66677f26e4e7d1e39a4d773202e0efdc1ce"
RELEASES = {40: STEP40_SHA256, 180: V22_SHA256}


def _release_config(metadata, target, *, rapid=False):
    if (target.get("architectures") != ["Qwen4ExpForCausalLM"]
            or target.get("num_hidden_layers") != 40 or target.get("hidden_size") != 2048
            or target.get("hc_count") != 4
            or target.get("layer_types") != (["linear_attention"] * 3 + ["full_attention"]) * 10):
        raise ValueError("loop adapter requires the Qwen4-35B-A3B 40-layer, 4 x 2048 stream target")
    if not rapid and (metadata.get("format") != "looped-qwen4-exp-v1" or metadata.get("version") != 1
                      or metadata.get("step") not in RELEASES):
        raise ValueError("expected Qwen4-35B-A3B step-40 or v2.2 loop metadata")
    expected = {
        "core_start": CORE[0], "core_end": CORE[1], "hc_count": 4, "hidden_size": 2048,
        "num_passes": 3, "max_trained_passes": 3, "max_passes": 8,
        "entry_rank": 128, "mixer_rank": 128, "mixer_layers": list(MIXER_LAYERS),
        "s_hat_mode": "rms_match", "delta_rms_match": True, "mixer_source": "core_exit",
        "per_pass_conditioning": True, "loop_cd_omega": 0.0, "lora_rank": 16,
        "coda_lora_rank": 16, "coda_lora_layers": 8, "gate_lora_rank": 16,
        "coda_gate_lora_rank": 0,
    }
    if rapid:
        # The pinned vLLM sidecar has no LoRAs, two trained slots and no unused slots.
        expected.update(max_passes=3, lora_rank=0, coda_lora_rank=0, coda_lora_layers=0)
        del expected["gate_lora_rank"], expected["coda_gate_lora_rank"]
    elif metadata["step"] == 180:
        expected.update(lora_rank=0, coda_lora_rank=0, coda_lora_layers=0, gate_lora_rank=0, anchor_dropout=0.0)
    config = metadata.get("loop_config", {})
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"unsupported Qwen4-35B-A3B loop {field}: expected {value!r}")
    return {
        "architectures": ["Qwen4ExpLoopAdapter"], "core_layers": list(CORE),
        "passes": config["num_passes"], "trained_passes": config["max_trained_passes"],
        "gate_slots": config["max_passes"] - 1, "hc_count": config["hc_count"],
        "hidden_size": config["hidden_size"], "entry_rank": config["entry_rank"],
        "mixer_rank": config["mixer_rank"], "mixer_layers": config["mixer_layers"],
        "delta_scale": "rms_match", "checkpoint_sha256": RAPID_SHA256 if rapid else metadata["sha256"],
    }


def _active_fields(config):
    """Yield (stored name, binding, stored shape, artifact shape, zero-centred norm)."""
    streams, hidden = config["hc_count"], config["hidden_size"]
    width, slots = streams * hidden, config["gate_slots"]

    def group(stored, prefix, matrices, norms, gates):
        for suffix, role, shape in matrices:
            yield stored + suffix, prefix + role, shape, shape, False
        for suffix, role in norms:
            yield stored + suffix, prefix + role, (streams, hidden), (width,), True
        for role, base, per_pass, remaining in gates:
            yield stored + base, prefix + role, (streams, hidden), (width,), False
            for suffix, modifier in ((per_pass, "_pass"), (remaining, "_remaining")):
                yield stored + suffix, prefix + role + modifier, (slots, streams, hidden), (slots, width), False

    r = config["entry_rank"]
    yield from group("workspace_entry.", "loop/entry/",
                     (("entry_a", "down", (r, 2 * width)), ("entry_b", "up", (width, r))),
                     (("norm_s.weight", "state_norm"), ("norm_a.weight", "anchor_norm")),
                     (("state_gate", "g_state_base", "g_state_pass", "g_state_rem"),
                      ("mix_gate", "g_mix_base", "g_mix_pass", "g_mix_rem")))
    r = config["mixer_rank"]
    for layer in config["mixer_layers"]:
        yield from group(f"cross_pass_mixers.{layer}.", f"loop/layers/{layer}/mixer/",
                         (("mix_a", "down", (r, width)), ("mix_b", "up", (width, r))),
                         (("norm.weight", "norm"),),
                         (("kappa", "delta_kappa", "dkappa_pass", "dkappa_rem"),
                          ("gamma", "gamma", "gamma_pass", "gamma_rem")))


def _projection_fields(target, slots):
    """The release's rank-16 projections and their gate tables (only the core is gated)."""
    h = target["hidden_size"]
    q = target["head_dim"] * target["num_attention_heads"]
    kv = target["head_dim"] * target["num_key_value_heads"]
    values = target["linear_num_value_heads"]
    vk = values * target["linear_value_head_dim"]
    kk = target["linear_num_key_heads"] * target["linear_key_head_dim"]
    shared = target["shared_expert_intermediate_size"]
    for layer in range(CORE[0], CORE[1] + 8):
        projections = {
            "mlp.shared_expert.gate_proj": (h, shared),
            "mlp.shared_expert.up_proj": (h, shared),
            "mlp.shared_expert.down_proj": (shared, h),
        }
        if layer < CORE[1]:
            projections["mlp.gate.lora_proj"] = (h, target["num_experts"])
        if target["layer_types"][layer] == "full_attention":
            projections.update({"self_attn.q_proj": (h, 2 * q), "self_attn.k_proj": (h, kv),
                                "self_attn.v_proj": (h, kv), "self_attn.o_proj": (q, h)})
        else:
            projections.update({"linear_attn.in_proj_qkv": (h, 2 * kk + vk),
                                "linear_attn.in_proj_z": (h, vk), "linear_attn.in_proj_a": (h, values),
                                "linear_attn.in_proj_b": (h, values), "linear_attn.out_proj": (vk, h)})
        for module, (inputs, outputs) in projections.items():
            prefix = f"layers.{layer}.{module}."
            yield prefix + "lora_a", (16, inputs)
            yield prefix + "lora_b", (outputs, 16)
            if layer < CORE[1]:
                yield prefix + "pass_delta", (slots, 16)
                yield prefix + "rem_delta", (slots, 16)


def _checked_values(source, name, shape, dtype="F32"):
    info = source.describe(name)
    if info.dtype != dtype or info.shape != shape:
        raise ValueError(f"{name}: expected {dtype} {shape}, got {info.dtype} {info.shape}")
    values = source.read_flat(name)
    if not torch.isfinite(values).all().item():
        raise ValueError(f"{name}: loop parameter contains non-finite values")
    return values


def build_companion(target: dict, source: SafetensorsSource) -> Model:
    """Read the target's config and the author's .safetensors/.json pair. No base tensors are read."""
    data = source.path.with_suffix(".json").read_bytes()
    metadata = json.loads(data)
    rapid = hashlib.sha256(data).hexdigest() == RAPID_METADATA_SHA256
    config = _release_config(metadata, target, rapid=rapid)
    with source.path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != config["checkpoint_sha256"]:
            raise ValueError("loop checkpoint SHA-256 differs from its metadata")
    model = Model({"loop": {"target": "text", "config": config}}, target=target)
    active = list(_active_fields(config))
    projections = dict(_projection_fields(target, config["gate_slots"])) if metadata.get("step") == 40 else {}
    shapes = {name: shape for name, _, shape, _, _ in active} | projections
    names = set(source.weight_map)
    if names != shapes.keys():
        raise ValueError(f"loop tensor names differ: missing {sorted(shapes.keys() - names)[:4]}, "
                         f"unexpected {sorted(names - shapes.keys())[:4]}")
    if not rapid and (metadata.get("num_tensors") != len(shapes)
            or metadata.get("num_parameters") != sum(prod(shape) for shape in shapes.values())):
        raise ValueError("loop tensor counts differ from metadata")
    for name, shape in projections.items():
        values = _checked_values(source, name, shape)
        if name.endswith(".lora_b") and values.count_nonzero().item():
            raise ValueError(f"{name}: nonzero projection updates are unsupported")
    for name, binding, shape, output_shape, is_norm in active:
        matrix = name.endswith((".entry_a", ".entry_b", ".mix_a", ".mix_b"))
        dtype = "BF16" if rapid and matrix else "F32"
        values = _checked_values(source, name, shape, dtype).float().reshape(output_shape)
        if is_norm:
            # Match the v1 offset convention and Rapid's vLLM GroupedOnePlusRMSNorm
            # for its cross_pass_mixers export (not the separate core_steps export).
            values = values + 1.0
        model.add(Parameter(binding, output_shape, array_source(values, name),
                            direct_format="fp32", residency="loop"))
    if not rapid and config["checkpoint_sha256"] != RELEASES[metadata["step"]]:
        raise ValueError("unsupported Qwen4-35B-A3B checkpoint: expected the published SHA-256 for this step")
    return model

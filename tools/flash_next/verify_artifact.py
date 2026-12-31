"""Word-equality qualification of a Qwen4Exp artifact against its checkpoint (design §6.1, §16.3).

    python -m tools.flash_next.verify_artifact --model CHECKPOINT --artifact OUT.infernix \
        [--ngram OUT.ngram] [--ngram-rows all|N]

Every logical parameter the recipe stores as the checkpoint has it must equal the checkpoint's words:

- each routed expert's E2M1 codes, E4M3 block scales and FP32 multiplier (decoded from the
  ``nvfp4_expert_rg16_v1`` record): ModelOpt's ``weight_scale_2`` with its gate/up/down
  ``input_scale`` words, or a weight-only compressed-tensors export's reciprocal global scale; or,
  for Qwen's official FP8 checkpoint, each ``fp8_expert_b128_v1`` record byte for byte (its E4M3FN
  codes and BF16 tile scales);
- every FP8 row-scaled projection's E4M3FN codes and BF16 row scales, and every MXFP8 projection's
  E4M3FN codes and UE8M0 group scales (``fp8_e4m3fn_g32_e8m0``);
- every dense ``nvfp4_mul`` matrix's E2M1 codes, E4M3 block scales and FP32 multiplier, decoded from
  ``nvfp4_rg16_v1`` (FP4-Local's weight-only NVFP4 vision MLPs and merger);
- every BF16 and FP32 tensor bit for bit, and every FP32 widening of a BF16 tensor exactly;
- every tensor stored as the BF16 rounding of exact source values (FP4-Local's small MXFP8 classes:
  GDN a/b and the vision attention) as that one rounding; values it does not hold exactly are
  counted per tensor (``rounded``), not as mismatches;
- the n-gram volume's header, geometry and id, and its rows (all of them, or a sample): FP8 rows
  equal the checkpoint's FP8 words, or its BF16 table's per-tensor quantization; the BF16 rows of an
  artifact bound to a BF16 volume equal its BF16 table, or quantize to its FP8 table's words
  (qwen4_exp.NgramTable); NVFP4 rows equal the checkpoint's codes and block scales, and the header
  its format tag and FP32 multiplier.

Parameters the recipe re-quantizes (``q8_g32_fp16``/``q4_g64_fp16``/``q2_g64_fp16``: every recipe's MTP drafter,
recipes B and C's 8-bit classes) are listed per component, not compared. Recipe A passes with only
the drafter re-quantized. With --qwen4-fp8 the MTP codes are checked against their source
at the stored scales. The separate DFlash2 companion uses verify_companion.

Source names and axes come from the converter's logical model, so this proves the writer, the
recipe and the bindings; the model's semantics are proven by tools/flash_next/reference.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import struct
import time

import torch

import numpy as np

from tools.artifact.codecs.fp8_b128 import decode_expert as decode_fp8_expert
from tools.artifact.codecs.fp8_g32 import decode_fp8_group_scaled_words
from tools.artifact.codecs.fp8_row import decode_fp8_row_scaled_words
from tools.artifact.codecs.nvfp4_expert import decode_nvfp4_expert_bank_words, decode_nvfp4_rg16_words
from tools.artifact.layouts import fp8_expert_geometry
from tools.artifact.reader import Artifact
from tools.convert import qwen4_exp
from tools.convert.methods import bf16_from_float64
from tools.convert.sources.modelopt import nvfp4_matrix_words, nvfp4_packed_matrix_words
from tools.convert.sources.safetensors import SafetensorsSource

_FP8_ROWS = "fp8_e4m3fn_row_bf16"
_FP8_GROUPS = "fp8_e4m3fn_g32_e8m0"

_WORD = {"bf16": (torch.bfloat16, 2), "fp32": (torch.float32, 4), "int32": (torch.int32, 4)}
# Formats the recipe produces by re-quantizing a BF16/FP32 source rather than
# storing it verbatim. `nvfp4` appears only in the W4 dense tier of
# `qwen3_8_flash_next_nvfp4_w4dense` (design §6.1), where the dense packed
# projections move from q8_g32_fp16/bf16 to a 4-bit MSE codec.
_REQUANTIZED = {"q8_g32_fp16", "q4_g64_fp16", "q2_g64_fp16", "nvfp4"}


def _binding_formats(artifact: Artifact, binding: dict) -> set[str]:
    parts = binding["parts"] if "parts" in binding else [{"object": binding["object"]}]
    return {artifact.object(part["object"]).format for part in parts}


def _binding_values(artifact: Artifact, binding: dict) -> tuple[str, torch.Tensor]:
    parts = binding["parts"] if "parts" in binding else [{"object": binding["object"]}]
    formats, chunks = set(), []
    for part in parts:
        obj = artifact.object(part["object"])
        formats.add(obj.format)
        dtype, width = _WORD[obj.format]
        begin, end = part.get("range", (0, obj.bytes // width))
        raw = artifact.read_range(obj.offset + begin * width, (end - begin) * width)
        chunks.append(torch.frombuffer(bytearray(raw), dtype=dtype))
    if len(formats) != 1:
        raise ValueError("a direct binding mixes formats")
    return formats.pop(), torch.cat(chunks)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


def verify_fp8_rows(artifact, store, binding, parameter) -> bool:
    """The bound rows' E4M3FN codes and BF16 row scales equal the source's encoded rows."""

    n, k = parameter.shape
    expected = parameter.source_factory(store, _FP8_ROWS).read_encoded(0, n)
    parts = binding["parts"] if "parts" in binding else [{"object": binding["object"]}]
    codes, scales = [], []
    for part in parts:
        obj = artifact.object(part["object"])
        c, s = decode_fp8_row_scaled_words(artifact.read_object(obj.id), obj.shape)
        begin, end = part.get("range", (0, obj.shape[0] * obj.shape[1]))
        codes.append(c[begin // k : end // k])
        scales.append(s[begin // k : end // k])
    return torch.equal(torch.cat(codes), expected.codes.reshape(n, k)) and torch.equal(
        torch.cat(scales).view(torch.int16), expected.scales.to(torch.bfloat16).view(torch.int16))


def verify_fp8_groups(artifact, store, binding, parameter) -> bool:
    """The bound rows' E4M3FN codes and UE8M0 group scales equal the source's encoded rows."""

    n, k = parameter.shape
    expected = parameter.source_factory(store, _FP8_GROUPS).read_encoded(0, n)
    parts = binding["parts"] if "parts" in binding else [{"object": binding["object"]}]
    codes, scales = [], []
    for part in parts:
        obj = artifact.object(part["object"])
        c, s = decode_fp8_group_scaled_words(artifact.read_object(obj.id), obj.shape)
        begin, end = part.get("range", (0, obj.shape[0] * obj.shape[1]))
        codes.append(c[begin // k : end // k])
        scales.append(s[begin // k : end // k])
    return torch.equal(torch.cat(codes), expected.codes) and torch.equal(torch.cat(scales), expected.scales)


def verify_rg16(artifact, store, binding, parameter) -> bool:
    """A dense ``nvfp4_rg16_v1`` matrix bound whole: its codes, E4M3 block scales and FP32 multiplier
    word equal the checkpoint's (the source's ``nvfp4_mul`` encoded rows)."""

    if "object" not in binding:
        return False
    obj = artifact.object(binding["object"])
    if obj.layout != "nvfp4_rg16_v1" or tuple(obj.shape) != parameter.shape:
        return False
    words = decode_nvfp4_rg16_words(artifact.read_object(obj.id), obj.shape)
    expected = parameter.source_factory(store, "nvfp4_mul").read_encoded(0, parameter.shape[0])
    multiplier = words["multiplier"].reshape(1).view(torch.uint8).numpy().tobytes()
    return (torch.equal(words["codes"], expected.codes) and torch.equal(words["scales"], expected.scales)
            and multiplier == expected.weight_multiplier)


def verify_bank(artifact, store, binding, prefix, shape, packed) -> int:
    obj = artifact.object(binding["object"])
    words = decode_nvfp4_expert_bank_words(artifact.read_object(obj.id), shape)
    read = nvfp4_packed_matrix_words if packed else nvfp4_matrix_words
    e, h, i = shape
    bad = 0
    for x in range(e):
        for role, rows, cols in (("gate", i, h), ("up", i, h), ("down", h, i)):
            src = read(store, f"{prefix}{x}.{role}_proj", (rows, cols))
            col = {"gate": 0, "up": 1, "down": 2}[role]
            ok = (
                torch.equal(words[f"{role}_codes"][x], src.codes)
                and torch.equal(words[f"{role}_scales"][x], src.scales)
                and torch.equal(words["multipliers"][x, col].view(torch.int32), src.weight_scale_2.view(torch.int32))
            )
            bad += not ok
    return bad


def _checkpoint_fp8(store, leaf, shape):
    # Read the checkpoint directly. Compare the scale as FP32 words, independently
    # of the converter's narrowing and its orientation checks.
    weight, scale = leaf + ".weight", leaf + ".weight_scale_inv"
    tiles = tuple(n // 128 for n in shape)
    if (store.describe(weight).dtype != "F8_E4M3" or tuple(store.describe(weight).shape) != shape
            or store.describe(scale).dtype not in ("BF16", "F32") or tuple(store.describe(scale).shape) != tiles):
        raise ValueError(f"{leaf}: unexpected block-FP8 matrix")
    codes = store.read_flat(weight).view(torch.uint8).reshape(shape).numpy()
    words = store.read_flat(scale).float().view(torch.int32).reshape(tiles).numpy().view("<u4")
    return codes, words


def verify_fp8_bank(artifact, binding, source: qwen4_exp.Fp8ExpertBankSource, differences=None) -> int:
    """Each ``fp8_expert_b128_v1`` record equals the checkpoint's codes and BF16 tile scales of its
    expert, then zero padding; returns the mismatching experts."""

    obj = artifact.object(binding["object"])
    g = fp8_expert_geometry(obj.format, obj.shape)
    if tuple(obj.shape) != source.shape or obj.layout != "fp8_expert_b128_v1":
        raise ValueError(f"{source.label}: stored bank differs from the checkpoint's shape or layout")
    _, hidden, inter = source.shape
    pad = bytes(g.record_stride - g.record_bytes)
    bad = 0
    for e in range(source.shape[0]):
        record = artifact.read_range(obj.offset + e * g.record_stride, g.record_stride)
        leaf = f"{source.prefix}{e}."
        same = record[g.record_bytes:] == pad
        matrices = decode_fp8_expert(record, hidden, inter)
        for role, (codes, words) in zip(("gate", "up", "down"), matrices, strict=True):
            shape = (hidden, inter) if role == "down" else (inter, hidden)
            name = leaf + role + "_proj"
            expected, scales = _checkpoint_fp8(source.store, name, shape)
            for field, left, right in (("weight", expected, codes),
                                       ("weight_scale_inv", scales, words.astype("<u4") << 16)):
                if not np.array_equal(left, right):
                    same = False
                    if differences is not None and not differences:
                        index = np.unravel_index(np.argmax(left != right), left.shape)
                        differences.append(dict(tensor=f"{name}.{field}", index=list(map(int, index))))
        bad += not same
    return bad


def verify_ngram(source: qwen4_exp.NgramTable, path: Path, table: dict, rows: str,
                 differences=None) -> tuple[int, int]:
    shards = source.shards
    bf16 = table["format"] == "bf16"

    def mismatches(name: str, begin: int, end: int, vol: torch.Tensor) -> int:
        # FP8 rows equal the checkpoint's words; BF16 rows are its BF16 table (NgramTable.bf16_rows_match).
        if bf16:
            invalid = ~source.bf16_rows_match(name, begin, end, vol)
        else:
            invalid = (vol != source.codes(name, begin, end)).any(dim=1)
        count = int(invalid.sum())
        if count and differences is not None and not differences:
            differences.append(dict(tensor=name, row=begin + int(invalid.byte().argmax())))
        return count

    with path.open("rb") as stream:
        header = stream.read(qwen4_exp.NGRAM_HEADER.size)
        magic, version, header_bytes, nrows, row_bytes, per_block, block_bytes, blocks, vid = (
            qwen4_exp.NGRAM_HEADER.unpack(header)
        )
        expected = (qwen4_exp.NGRAM_MAGIC, qwen4_exp.NGRAM_VERSION, table["header_bytes"], table["rows"],
                    table["row_bytes"], table["rows_per_block"], table["block_bytes"], table["blocks"])
        if (magic, version, header_bytes, nrows, row_bytes, per_block, block_bytes, blocks) != expected:
            raise ValueError("n-gram volume header differs from the artifact's table geometry")
        if vid.hex() != table["volume_id"]:
            raise ValueError("n-gram volume id differs from the artifact's")
        if path.stat().st_size != table["file_bytes"]:
            raise ValueError("n-gram volume size differs from its geometry")
        if table["format"] == "nvfp4":
            stream.seek(0)
            fields = stream.read(qwen4_exp.NGRAM_NVFP4_SCALE_OFFSET + qwen4_exp.NGRAM_NVFP4_SCALE.size)
            tag = qwen4_exp.NGRAM_FORMAT.unpack_from(fields, qwen4_exp.NGRAM_FORMAT_OFFSET)[0]
            bits = qwen4_exp.NGRAM_NVFP4_SCALE.unpack_from(fields, qwen4_exp.NGRAM_NVFP4_SCALE_OFFSET)[0]
            if tag != qwen4_exp.NGRAM_FORMAT_CODES["nvfp4"] or bits != (
                source.nvfp4_scale().view(torch.int32).item() & 0xFFFFFFFF
            ):
                raise ValueError("NVFP4 n-gram volume header differs from the table's format or multiplier")
        starts, total = [], 0
        for name, count in shards:
            starts.append(total)
            total += count
        if rows == "all":
            checked = bad = 0
            for (name, count), first in zip(shards, starts):
                step = 1 << 20
                for begin in range(0, count, step):
                    end = min(count, begin + step)
                    r0, r1 = first + begin, first + end
                    b0, b1 = r0 // per_block, (r1 - 1) // per_block
                    stream.seek(header_bytes + b0 * block_bytes)
                    raw = torch.frombuffer(bytearray(stream.read((b1 - b0 + 1) * block_bytes)), dtype=torch.uint8)
                    vol = raw.reshape(-1, block_bytes)[:, : per_block * row_bytes].reshape(-1, row_bytes)
                    vol = vol[r0 - b0 * per_block : r1 - b0 * per_block]
                    bad += mismatches(name, begin, end, vol)
                    checked += end - begin
            return checked, bad
        rng = random.Random(7)
        sample = sorted(rng.randrange(nrows) for _ in range(int(rows)))
        bad = 0
        for r in sample:
            index = max(i for i, s in enumerate(starts) if s <= r)
            name, _ = shards[index]
            local = r - starts[index]
            stream.seek(header_bytes + (r // per_block) * block_bytes + (r % per_block) * row_bytes)
            vol = torch.frombuffer(bytearray(stream.read(row_bytes)), dtype=torch.uint8).reshape(1, row_bytes)
            bad += mismatches(name, local, local + 1, vol)
        return len(sample), bad


class DraftVerifier:
    """Decode physical draft planes, check source bindings and nearest codes at stored scales."""

    def __init__(self, artifact):
        from functools import lru_cache

        self.artifact = artifact
        # MTP interleaves gate/up and down bindings across all experts.
        self.planes = lru_cache(maxsize=3)(self._planes)
        self.checked = {}

    def _planes(self, key):
        from tools.artifact.codecs.nvfp4 import decode_nvfp4_words
        from tools.artifact.codecs.row_split import decode_row_split_codes

        obj = self.artifact.object(key)
        raw = self.artifact.read_object(key)
        if obj.format == "nvfp4":
            packed, scales, divisor = decode_nvfp4_words(raw, obj.shape)
            codes = torch.stack([packed & 15, packed >> 4], dim=-1)
            steps = scales.view(torch.float8_e4m3fn).float() / divisor
            return codes.reshape(-1, 16), steps.reshape(-1, 1)
        scales, codes = decode_row_split_codes(raw, obj.format, obj.shape)
        if obj.shape[-1] != codes.shape[-1] * codes.shape[-2]:
            raise ValueError(f"{key}: unexpected padded draft rows")
        return codes.reshape(-1, codes.shape[-1]), scales.float().reshape(-1, 1)

    def check(self, name, binding, parameter):
        from tools.artifact.schema import binding_parts
        from tools.artifact.formats import get_format

        fmt = ("nvfp4" if name.startswith("dflash2/") and "/mlp/" in name else
               "q4_g64_fp16" if "/moe/experts/" in name else "q8_g32_fp16")
        if _binding_formats(self.artifact, binding) != {fmt}:
            raise ValueError(f"{name}: expected {fmt}")
        source = parameter.source.values().float().reshape(-1)
        cursor = 0
        error = 0.
        for key, begin, end in binding_parts(binding, self.artifact.by_id):
            codes, steps = self.planes(key)
            width = codes.shape[1]
            if begin % width or end % width:
                raise ValueError(f"{name}: partial draft group")
            span = slice(begin // width, end // width)
            x = source[cursor:cursor + end - begin].reshape(-1, width)
            code, step = codes[span], steps[span]
            if not torch.isfinite(step).all() or ((step == 0) & (x.abs().amax(1, keepdim=True) != 0)).any():
                raise ValueError(f"{name}: invalid draft scale")
            if fmt == "nvfp4":
                levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
                mid = (levels[1:] + levels[:-1]) / 2
                ratio = x.abs() / torch.where(step == 0, 1., step)
                magnitude = torch.bucketize(ratio, mid)
                # At a midpoint, the even code wins.
                magnitude += (magnitude % 2 == 1) & (ratio == mid[magnitude.clamp_max(6)])
                expected = magnitude + 8 * ((x < 0) & (magnitude != 0))
                decoded = levels[(code & 7).long()] * torch.where(code >= 8, -step, step)
            else:
                spec = get_format(fmt)
                reciprocal = torch.where(step == 0, 0., step.double().reciprocal().float())
                expected = (x * reciprocal).round().clamp(spec.qmin, spec.qmax)
                decoded = code * step
            bad = code != expected
            if bad.any():
                first = cursor + int(bad.flatten().byte().argmax())
                raise ValueError(f"{name}: {int(bad.sum())} wrong {fmt} codes, first at {first}")
            error += (decoded - x).square().sum(dtype=torch.float64).item()
            cursor += end - begin
        if cursor != source.numel():
            raise ValueError(f"{name}: incomplete draft binding")
        self.checked[name] = dict(format=fmt, words=cursor, mse=error / cursor)


def verify_companion(target, draft, path):
    with SafetensorsSource(target) as base, SafetensorsSource(draft) as source, Artifact(path) as artifact:
        model = qwen4_exp.build_dflash2_companion(base, source)
        if model.components != artifact.directory.components or set(model.parameters) != set(artifact.directory.bindings):
            raise ValueError("DFlash2 target configuration or bindings differ")
        verifier = DraftVerifier(artifact)
        for name, parameter in model.parameters.items():
            binding = artifact.directory.bindings[name]
            if _binding_formats(artifact, binding) & _REQUANTIZED:
                verifier.check(name, binding, parameter)
            else:
                fmt, stored = _binding_values(artifact, binding)
                expected = parameter.source.values()
                if stored.dtype != expected.dtype or not torch.equal(_bits(stored), _bits(expected)):
                    raise ValueError(f"{name}: DFlash2 {fmt} mismatch")
        return dict(artifact_id=artifact.artifact_id.hex(), tensors=len(model.parameters), compressed=verifier.checked)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--ngram", type=Path)
    parser.add_argument("--ngram-rows", default="200000", help="'all' or a sample size")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--qwen4-fp8", action="store_true", help="require the complete, unmodified official FP8 target")
    args = parser.parse_args()
    start = time.time()
    report = {"experts": 0, "expert_mismatches": 0, "tensors": 0, "tensor_mismatches": [],
              "input_scale_mismatches": 0, "requantized": {}, "rounded": {}}
    with SafetensorsSource(args.model) as store, Artifact(args.artifact) as artifact:
        text = artifact.directory.components["text"]["config"]
        components = tuple(artifact.directory.components)
        model = qwen4_exp.build_model(store, components=components, ngram_format=text["ngram_table"]["format"])
        report["artifact_id"] = artifact.artifact_id.hex()
        report["volume_id"] = text["ngram_table"]["volume_id"]
        report["first_expert_difference"] = []
        report["first_tensor_difference"] = {}
        report["first_ngram_difference"] = []
        if args.qwen4_fp8:
            from tools.convert.official_recipes import qwen4_35b_a3b_fp8
            from tools.convert.recipe import Recipe

            qwen4_35b_a3b_fp8(model, Recipe(model), {})
            if set(components) != {"text", "vision", "mtp"} or not args.ngram or args.ngram_rows != "all":
                raise ValueError("FP8 verification requires text, vision, MTP and all n-gram rows")
            table = text["ngram_table"]
            if table["format"] != "fp8_e4m3fn" or {**model.config["ngram_table"], "volume_id": table["volume_id"]} != table:
                raise ValueError("FP8 table metadata differs from the checkpoint")
            for key, value in model.config.items():
                if key != "ngram_table" and text.get(key) != value:
                    raise ValueError(f"target configuration mismatch: {key}")
            for key, payload in model.resources.items():
                if artifact.read_object(key) != payload:
                    raise ValueError(f"resource mismatch: {key}")
            for use in artifact.directory.uses:
                if use["parameter"].startswith(("text/", "vision/")) and use["activation_policy"] != "A16Only":
                    raise ValueError(f"reduced-precision target use: {use}")
            source_table = qwen4_exp.ngram_table(store, text)
            if source_table.bf16 or source_table.nvfp4:
                raise ValueError("source must contain native FP8 rows")
            from tools.flash_next.ngram_p12 import Volume

            volume = Volume(args.ngram)
            if volume.tag not in (0, 1) or volume.fp8_scale != qwen4_exp.bf16_bits(source_table.scale()):
                raise ValueError("FP8 volume format or scale mismatch")
            qwen4_exp.read_ngram_volume_id(source_table, args.ngram)
        # The proposal head (--lm-head-draft) is built from a frequency ranking, and the heads' 2-bit screens
        # (--screen-heads) from the LM head, outside the logical model.
        bindings = {k: v for k, v in artifact.directory.bindings.items() if not k.startswith(("proposal/", "screen/"))}
        report["proposal_bindings"] = sum(1 for k in artifact.directory.bindings if k.startswith("proposal/"))
        report["screen_bindings"] = sum(1 for k in artifact.directory.bindings if k.startswith("screen/"))
        if set(model.parameters) != set(bindings):
            missing = sorted(set(model.parameters) - set(bindings))[:5]
            extra = sorted(set(bindings) - set(model.parameters))[:5]
            raise ValueError(f"artifact bindings differ from the logical model: {missing} {extra}")
        verifier = DraftVerifier(artifact) if args.qwen4_fp8 else None
        if verifier:
            report["mtp_compressed"] = verifier.checked
        for name, parameter in model.parameters.items():
            binding = bindings[name]
            if name.endswith("/moe/experts") and name.startswith("text/"):
                source = parameter.source
                if isinstance(source, qwen4_exp.Fp8ExpertBankSource):
                    report["expert_mismatches"] += verify_fp8_bank(
                        artifact, binding, source, report["first_expert_difference"])
                else:
                    report["expert_mismatches"] += verify_bank(artifact, store, binding, source.prefix, source.shape,
                                                               source.packed)
                report["experts"] += source.shape[0]
                print(f"{name}: {source.shape[0]} experts verified ({time.time() - start:.0f}s)", flush=True)
                continue
            formats = _binding_formats(artifact, binding)
            if args.qwen4_fp8 and name.startswith(("text/", "vision/")) and not formats <= {"bf16", "fp32"}:
                raise ValueError(f"{name}: unexpected target representation {formats}")
            if formats & _REQUANTIZED:
                if verifier:
                    verifier.check(name, binding, parameter)
                component = name.split("/", 1)[0]
                report["requantized"][component] = report["requantized"].get(component, 0) + 1
                continue
            if formats == {_FP8_ROWS}:
                report["tensors"] += 1
                if not verify_fp8_rows(artifact, store, binding, parameter):
                    report["tensor_mismatches"].append(name)
                continue
            if formats == {_FP8_GROUPS}:
                report["tensors"] += 1
                if not verify_fp8_groups(artifact, store, binding, parameter):
                    report["tensor_mismatches"].append(name)
                continue
            if formats == {"nvfp4_mul"}:
                report["tensors"] += 1
                if not verify_rg16(artifact, store, binding, parameter):
                    report["tensor_mismatches"].append(name)
                continue
            fmt, stored = _binding_values(artifact, binding)
            expected = parameter.source.values()
            if name.endswith("/moe/expert_input_scales"):
                report["input_scale_mismatches"] += int((_bits(stored) != _bits(expected.to(torch.float32))).sum())
                continue
            report["tensors"] += 1
            if args.qwen4_fp8 and name.startswith(("text/", "vision/")) and expected.dtype != stored.dtype:
                raise ValueError(f"{name}: target dtype changed from {expected.dtype} to {stored.dtype}")
            if expected.dtype == torch.float64 and fmt == "bf16":
                # Exact source values (MXFP8 or weight-only NVFP4) stored as their one BF16 rounding.
                if not torch.equal(_bits(stored), _bits(bf16_from_float64(expected))):
                    report["tensor_mismatches"].append(name)
                inexact = int((stored.to(torch.float64) != expected).sum())
                if inexact:
                    report["rounded"][name] = inexact
                continue
            # BF16 and FP32 sources: kept bit for bit, or BF16 widened exactly to FP32.
            if expected.dtype not in (torch.bfloat16, torch.float32) or not torch.equal(
                _bits(stored), _bits(expected.to(_WORD[fmt][0]))
            ) or (expected.dtype == torch.float32 and fmt != "fp32"):
                report["tensor_mismatches"].append(name)
                if not report["first_tensor_difference"] and expected.dtype == stored.dtype:
                    bad = _bits(stored) != _bits(expected)
                    report["first_tensor_difference"] = dict(tensor=name, index=int(bad.flatten().byte().argmax()))
        if args.ngram is not None:
            table = text["ngram_table"]
            checked, bad = verify_ngram(qwen4_exp.ngram_table(store, text), args.ngram, table, args.ngram_rows,
                                         report["first_ngram_difference"])
            report["ngram_rows_checked"], report["ngram_row_mismatches"] = checked, bad
    if args.qwen4_fp8 and (report["experts"] != 10240 or report["ngram_rows_checked"] != 160003584):
        raise ValueError("incomplete Qwen4-35B verification")
    report["seconds"] = time.time() - start
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    ok = (not report["expert_mismatches"] and not report["tensor_mismatches"]
          and not report["input_scale_mismatches"] and not report.get("ngram_row_mismatches"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

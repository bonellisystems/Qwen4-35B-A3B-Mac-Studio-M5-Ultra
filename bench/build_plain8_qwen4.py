#!/usr/bin/env python3
"""Build bonelli--Qwen4-35B-A3B-M5-PLAIN8: Native Full-K Per-Channel Symmetric INT8 Qwen4-35B-A3B.

Directly quantizes official Alibaba Pure BF16 (Qwen/Qwen4-35B-A3B) into per-channel symmetric
int8 (weight: I8 [..., N, K], weight_scale: F32 [..., N, 1]) with ZERO double quantization:
  - Keeps 231 small/sensitive non-GEMM / router / indexer / gate / inject / embed_tokens modules
    as 100% BIT-EXACT official Alibaba Pure BF16 (enabling zero-stage BF16 NAX for routers &
    QSA sparse indexers + exact F32 GDN alpha/beta gates).
  - Quantizes ALL 415 heavy dense projections (GDN qkv/z/out, QSA q/k/v/o, HC down/up, shared
    experts, PLE key/value, lm_head) + ALL 120 routed MoE expert stacks (40 layers x 256 experts,
    gate/up/down directly from Alibaba BF16 experts.gate_up_proj & experts.down_proj) to PLAIN8:
      scale[n] = max_k(|W[n, k]|) / 127.0  (FP32)
      q[n, k]  = clip(rint(W[n, k] / scale[n]), -127, 127)  (INT8)
  - Preserves all 333 BF16 vision_tower tensors, 128 AF8G64 PLE ngram_embedding shards, and
    248 norms / conv1d / scalars / PLE metadata bit-for-bit from mlx-community/Qwen4-35B-A3B-8bit.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import struct
import time
from pathlib import Path
import numpy as np

HOME = Path.home()
BF16_DIR = HOME / "models/qwen4/Qwen--Qwen4-35B-A3B"
AF8_DIR = HOME / "models/qwen4/mlx-community--Qwen4-35B-A3B-8bit"
OUT_DIR = HOME / "models/qwen4/bonelli--Qwen4-35B-A3B-M5-PLAIN8"
SHARD_MAX_BYTES = 4_800_000_000  # ~4.5 GiB per safetensors shard

# Sensitive / non-GEMM / router / indexer / decay-gate modules kept in 100% exact Alibaba BF16
EXACT_BF16_SUFFIXES = (
    "model.embed_tokens",
    "attn_hyper_connection.block_inject_weight",
    "mlp_hyper_connection.block_inject_weight",
    "indexer.index_qk_proj",
    "mlp.gate",
    "mlp.shared_expert_gate",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
)


def read_st_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        return hdr, 8 + hdr_len


def read_slice(path: Path, offset: int, length: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(length)
        if len(data) != length:
            raise EOFError(f"Short read on {path} at {offset}: {len(data)} != {length}")
        return data


def quantize_bf16_to_plain8(raw_bf16: bytes, shape: list[int]) -> tuple[bytes, bytes, list[int]]:
    """Per-channel symmetric INT8 quantization along last axis (K) in FP32."""
    u16 = np.frombuffer(raw_bf16, dtype=np.uint16).reshape(shape)
    # Chunk along leading rows if huge (e.g. lm_head or 256-expert stack) to keep peak RAM tiny
    k = shape[-1]
    assert k % 256 == 0, f"PLAIN8 requires K % 256 == 0, got {shape}"
    lead = int(np.prod(shape[:-1]))
    u16_2d = u16.reshape(lead, k)
    q_out = np.empty((lead, k), dtype=np.int8)
    s_out = np.empty((lead,), dtype=np.float32)

    block_rows = max(1, min(lead, (64 * 1024 * 1024) // max(k * 4, 1)))
    for r0 in range(0, lead, block_rows):
        r1 = min(lead, r0 + block_rows)
        w = (u16_2d[r0:r1].astype(np.uint32) << 16).view(np.float32)
        amax = np.max(np.abs(w), axis=1)
        sc = (amax / 127.0).astype(np.float32)
        inv = np.where(sc > 0.0, 1.0 / sc, 0.0).astype(np.float32)
        q = np.clip(np.rint(w * inv[:, None]), -127.0, 127.0).astype(np.int8)
        q_out[r0:r1] = q
        s_out[r0:r1] = sc

    scale_shape = list(shape[:-1]) + [1]
    return q_out.tobytes(), s_out.tobytes(), scale_shape


def main() -> int:
    t0 = time.monotonic()
    assert BF16_DIR.is_dir(), f"Missing {BF16_DIR}"
    assert AF8_DIR.is_dir(), f"Missing {AF8_DIR}"

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bf16_idx = json.loads((BF16_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    af8_idx = json.loads((AF8_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    af8_headers: dict[str, tuple[dict, int]] = {}
    bf16_headers: dict[str, tuple[dict, int]] = {}

    def get_af8_meta(fname: str) -> tuple[dict, int]:
        if fname not in af8_headers:
            af8_headers[fname] = read_st_header(AF8_DIR / fname)
        return af8_headers[fname]

    def get_bf16_meta(fname: str) -> tuple[dict, int]:
        if fname not in bf16_headers:
            bf16_headers[fname] = read_st_header(BF16_DIR / fname)
        return bf16_headers[fname]

    af8_scales = sorted(k[:-7] for k in af8_idx if k.endswith(".scales"))
    dense_bases = [k for k in af8_scales if "switch_mlp" not in k and "ngram_embedding" not in k]
    switch_bases = [k for k in af8_scales if "switch_mlp" in k]
    ngram_bases = [k for k in af8_scales if "ngram_embedding" in k]
    assert len(dense_bases) == 646, f"Expected 646 dense bases, got {len(dense_bases)}"
    assert len(switch_bases) == 120, f"Expected 120 switch_mlp bases, got {len(switch_bases)}"
    assert len(ngram_bases) == 128, f"Expected 128 ngram bases, got {len(ngram_bases)}"

    # Classify the 646 dense bases -> exact BF16 vs PLAIN8
    exact_bf16_map: dict[str, str] = {}
    plain8_dense_map: dict[str, str] = {}
    for base in dense_bases:
        for cand in (
            f"model.{base}.weight",
            base.replace("language_model.model.", "model.language_model.") + ".weight",
            base.replace("language_model.", "") + ".weight",
        ):
            if cand in bf16_idx:
                bk = cand
                break
        else:
            raise RuntimeError(f"Could not find BF16 match for {base}")
        if any(base.endswith(sfx) for sfx in EXACT_BF16_SUFFIXES):
            exact_bf16_map[base] = bk
        else:
            plain8_dense_map[base] = bk

    assert len(exact_bf16_map) == 231, f"Expected 231 exact BF16 bases, got {len(exact_bf16_map)}"
    assert len(plain8_dense_map) == 415, f"Expected 415 PLAIN8 dense bases, got {len(plain8_dense_map)}"
    print(
        f"Plan: {len(exact_bf16_map)} exact Alibaba BF16, {len(plain8_dense_map)} PLAIN8 dense, "
        f"{len(switch_bases)} PLAIN8 routed MoE stacks (40x3x256), {len(ngram_bases)} AF8G64 PLE shards",
        flush=True,
    )

    # Collect items to emit. Each item is either:
    #   ("copy", key, path, offset, length, dtype, shape)
    #   ("quant_dense", base, bf16_path, offset, length, shape)
    #   ("quant_expert_half", base, bf16_path, offset, length, full_shape, half_idx)  # 0=gate, 1=up
    #   ("quant_expert_down", base, bf16_path, offset, length, shape)
    drop_keys = set()
    for base in dense_bases:
        drop_keys.add(f"{base}.scales")
        drop_keys.add(f"{base}.biases")
    for base in switch_bases:
        drop_keys.add(f"{base}.scales")
        drop_keys.add(f"{base}.biases")

    jobs: list[tuple] = []
    for k in sorted(af8_idx.keys()):
        if k in drop_keys:
            continue
        if k.endswith(".weight"):
            base = k[:-7]
            if base in exact_bf16_map:
                bk = exact_bf16_map[base]
                bf = bf16_idx[bk]
                hdr, off = get_bf16_meta(bf)
                m = hdr[bk]
                s, e = m["data_offsets"]
                assert m["dtype"] == "BF16"
                jobs.append(("copy", k, BF16_DIR / bf, off + s, e - s, "BF16", m["shape"]))
                continue
            if base in plain8_dense_map:
                bk = plain8_dense_map[base]
                bf = bf16_idx[bk]
                hdr, off = get_bf16_meta(bf)
                m = hdr[bk]
                s, e = m["data_offsets"]
                assert m["dtype"] == "BF16"
                jobs.append(("quant_dense", base, BF16_DIR / bf, off + s, e - s, m["shape"]))
                continue
            if base in switch_bases:
                # e.g. language_model.model.layers.0.mlp.switch_mlp.gate_proj
                parts = base.split(".")
                layer_idx = parts[3]
                proj = parts[-1]
                if proj in ("gate_proj", "up_proj"):
                    bk = f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"
                    bf = bf16_idx[bk]
                    hdr, off = get_bf16_meta(bf)
                    m = hdr[bk]
                    s, e = m["data_offsets"]
                    assert m["dtype"] == "BF16" and m["shape"] == [256, 1024, 2048], f"Bad shape {bk}: {m}"
                    jobs.append(("quant_expert_half", base, BF16_DIR / bf, off + s, e - s, m["shape"], 0 if proj == "gate_proj" else 1))
                elif proj == "down_proj":
                    bk = f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"
                    bf = bf16_idx[bk]
                    hdr, off = get_bf16_meta(bf)
                    m = hdr[bk]
                    s, e = m["data_offsets"]
                    assert m["dtype"] == "BF16" and m["shape"] == [256, 2048, 512], f"Bad shape {bk}: {m}"
                    jobs.append(("quant_expert_down", base, BF16_DIR / bf, off + s, e - s, m["shape"]))
                else:
                    raise RuntimeError(f"Unknown switch_mlp proj {base}")
                continue
        # Copy verbatim from AF8_DIR (vision, PLE shards, norms, conv1d, scalars)
        af = af8_idx[k]
        hdr, off = get_af8_meta(af)
        m = hdr[k]
        s, e = m["data_offsets"]
        jobs.append(("copy", k, AF8_DIR / af, off + s, e - s, m["dtype"], m["shape"]))

    # Group jobs into shards (~4.5 GB output each) and materialize in parallel per shard!
    def est_bytes(job: tuple) -> int:
        kind = job[0]
        if kind == "copy":
            return job[4]
        if kind == "quant_dense":
            sh = job[5]
            return int(np.prod(sh)) + int(np.prod(sh[:-1])) * 4
        if kind == "quant_expert_half":
            return 256 * 512 * 2048 + 256 * 512 * 4
        if kind == "quant_expert_down":
            return 256 * 2048 * 512 + 256 * 2048 * 4
        raise AssertionError(kind)

    shard_groups: list[list[tuple]] = [[]]
    cur_est = 0
    for j in jobs:
        eb = est_bytes(j)
        if shard_groups[-1] and cur_est + eb > SHARD_MAX_BYTES:
            shard_groups.append([])
            cur_est = 0
        shard_groups[-1].append(j)
        cur_est += eb

    n_shards = len(shard_groups)
    print(f"Writing {n_shards} safetensors shards using 12 worker threads ...", flush=True)

    def run_job(job: tuple) -> list[tuple[str, str, list[int], bytes]]:
        kind = job[0]
        if kind == "copy":
            _, k, path, offset, length, dtype, shape = job
            return [(k, dtype, shape, read_slice(path, offset, length))]
        if kind == "quant_dense":
            _, base, path, offset, length, shape = job
            raw = read_slice(path, offset, length)
            qb, sb, ssh = quantize_bf16_to_plain8(raw, shape)
            return [
                (f"{base}.weight", "I8", shape, qb),
                (f"{base}.weight_scale", "F32", ssh, sb),
            ]
        if kind == "quant_expert_half":
            _, base, path, offset, length, full_shape, half_idx = job
            raw = read_slice(path, offset, length)
            arr = np.frombuffer(raw, dtype=np.uint16).reshape(full_shape)
            sub = np.ascontiguousarray(arr[:, 0:512, :] if half_idx == 0 else arr[:, 512:1024, :])
            qb, sb, ssh = quantize_bf16_to_plain8(sub.tobytes(), [256, 512, 2048])
            return [
                (f"{base}.weight", "I8", [256, 512, 2048], qb),
                (f"{base}.weight_scale", "F32", ssh, sb),
            ]
        if kind == "quant_expert_down":
            _, base, path, offset, length, shape = job
            raw = read_slice(path, offset, length)
            qb, sb, ssh = quantize_bf16_to_plain8(raw, shape)
            return [
                (f"{base}.weight", "I8", shape, qb),
                (f"{base}.weight_scale", "F32", ssh, sb),
            ]
        raise AssertionError(kind)

    weight_map: dict[str, str] = {}
    total_size = 0
    plain8_count = 0

    with ThreadPoolExecutor(max_workers=12) as pool:
        for si, group in enumerate(shard_groups, 1):
            ts = time.monotonic()
            fname = f"model-{si:05d}-of-{n_shards:05d}.safetensors"
            results_nested = list(pool.map(run_job, group))
            tensors: list[tuple[str, str, list[int], bytes]] = []
            for items in results_nested:
                tensors.extend(items)
            header: dict[str, dict] = {}
            cur_off = 0
            for k, dtype, shape, data in tensors:
                header[k] = {
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [cur_off, cur_off + len(data)],
                }
                weight_map[k] = fname
                cur_off += len(data)
                if k.endswith(".weight_scale"):
                    plain8_count += 1
            hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
            pad = (8 - (len(hdr_bytes) % 8)) % 8
            if pad:
                hdr_bytes += b" " * pad
            out_path = OUT_DIR / fname
            with open(out_path, "wb") as out_f:
                out_f.write(struct.pack("<Q", len(hdr_bytes)))
                out_f.write(hdr_bytes)
                for _, _, _, data in tensors:
                    out_f.write(data)
            total_size += cur_off
            print(
                f"  [{si:2d}/{n_shards}] {fname}: {len(tensors):3d} tensors, {cur_off / 1e9:.2f} GB "
                f"({time.monotonic() - ts:.1f}s)",
                flush=True,
            )

    # Write model.safetensors.index.json
    (OUT_DIR / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Copy tokenizer / config files from AF8_DIR and update config.json quantization metadata
    for p in AF8_DIR.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
            shutil.copy2(p, OUT_DIR / p.name)

    cfg = json.loads((OUT_DIR / "config.json").read_text(encoding="utf-8"))
    ngram_q = {base: {"group_size": 64, "bits": 8, "mode": "affine"} for base in ngram_bases}
    q_meta = {"group_size": 64, "bits": 8, "mode": "affine", **ngram_q}
    cfg["quantization"] = q_meta
    cfg["quantization_config"] = q_meta
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    elapsed = time.monotonic() - t0
    print(
        f"\nDONE in {elapsed:.1f}s: {OUT_DIR}\n"
        f"  Total tensors: {len(weight_map)} ({plain8_count} PLAIN8 modules, {len(exact_bf16_map)} exact BF16, "
        f"{len(ngram_bases)} AF8G64 PLE shards)\n"
        f"  Total size   : {total_size / 1e9:.2f} GB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

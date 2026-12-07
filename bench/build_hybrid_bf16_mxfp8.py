#!/usr/bin/env python3
"""Build bonelli--Qwen4-35B-A3B-M5-BF16-MXFP8 via bit-exact safetensors byte transplant.

Zero-dependency (standard library only):
  - Transplants ALL 646 sensitive dense matrices (embed_tokens, lm_head, all 40 layers of
    Gated DeltaNet linear_attn, QSA self_attn + sparse indexer, HyperConnection mixers,
    MoE router gates, shared experts + gates, PLE key/value projections) as 100% BIT-EXACT
    unquantized official Alibaba BF16 bytes from Qwen/Qwen4-35B-A3B.
  - Preserves ALL 248 sparse/table matrices (120 routed MoE switch_mlp blocks + 128 PLE
    10M n-gram shards) in native Apple M5 hardware MXFP8 (gs=32) plus BF16 Vision & norms
    from Duckets/Qwen4-35B-A3B-Splash-8bit.
"""
from __future__ import annotations

import json
import shutil
import struct
import time
from collections import defaultdict
from pathlib import Path

HOME = Path.home()
BF16_DIR = HOME / "models/qwen4/Qwen--Qwen4-35B-A3B"
DUCK_DIR = HOME / "models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit"
OUT_DIR = HOME / "models/qwen4/bonelli--Qwen4-35B-A3B-M5-BF16-MXFP8"
SHARD_MAX_BYTES = 4_800_000_000  # ~4.8 GB per safetensors shard


def read_st_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        return hdr, 8 + hdr_len


def main() -> int:
    t0 = time.monotonic()
    assert BF16_DIR.is_dir(), f"Missing {BF16_DIR}"
    assert DUCK_DIR.is_dir(), f"Missing {DUCK_DIR}"

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bf16_idx = json.loads((BF16_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    duck_idx = json.loads((DUCK_DIR / "model.safetensors.index.json").read_text())["weight_map"]

    # Identify all 646 sensitive non-MoE / non-PLE-ngram quantized matrices in Duckets
    duck_scales = sorted(k[:-7] for k in duck_idx if k.endswith(".scales"))
    sensitive_bases = [k for k in duck_scales if "switch_mlp" not in k and "ngram_embedding" not in k]

    # Map every sensitive base -> exact official BF16 tensor name
    bf16_map: dict[str, str] = {}
    for base in sensitive_bases:
        for cand in (
            f"model.{base}.weight",
            base.replace("language_model.model.", "model.language_model.") + ".weight",
            base.replace("language_model.", "") + ".weight",
        ):
            if cand in bf16_idx:
                bf16_map[base] = cand
                break
        else:
            raise RuntimeError(f"Could not find BF16 match for {base}")

    print(f"Mapped {len(bf16_map)} / {len(sensitive_bases)} sensitive layers -> exact official BF16", flush=True)

    # Cache safetensors headers for both source dirs
    duck_headers: dict[str, tuple[dict, int]] = {}
    bf16_headers: dict[str, tuple[dict, int]] = {}

    def get_duck_meta(fname: str) -> tuple[dict, int]:
        if fname not in duck_headers:
            duck_headers[fname] = read_st_header(DUCK_DIR / fname)
        return duck_headers[fname]

    def get_bf16_meta(fname: str) -> tuple[dict, int]:
        if fname not in bf16_headers:
            bf16_headers[fname] = read_st_header(BF16_DIR / fname)
        return bf16_headers[fname]

    # Build final tensor plan: out_key -> (src_path, data_start, length, dtype, shape)
    drop_keys = set()
    for base in bf16_map:
        drop_keys.add(f"{base}.scales")
        drop_keys.add(f"{base}.biases")

    plan: list[tuple[str, Path, int, int, str, list[int]]] = []
    bf16_bytes = 0
    mxfp8_bytes = 0

    for k in sorted(duck_idx.keys()):
        if k in drop_keys:
            continue
        if k.endswith(".weight") and k[:-7] in bf16_map:
            bk = bf16_map[k[:-7]]
            bf = bf16_idx[bk]
            hdr, base_off = get_bf16_meta(bf)
            meta = hdr[bk]
            s, e = meta["data_offsets"]
            assert meta["dtype"] == "BF16", f"Expected BF16 for {bk}, got {meta['dtype']}"
            plan.append((k, BF16_DIR / bf, base_off + s, e - s, meta["dtype"], meta["shape"]))
            bf16_bytes += (e - s)
        else:
            df = duck_idx[k]
            hdr, base_off = get_duck_meta(df)
            meta = hdr[k]
            s, e = meta["data_offsets"]
            plan.append((k, DUCK_DIR / df, base_off + s, e - s, meta["dtype"], meta["shape"]))
            mxfp8_bytes += (e - s)

    print(
        f"Final tensor count: {len(plan)} | Transplanted BF16: {bf16_bytes / 1e9:.2f} GB | "
        f"Preserved MXFP8/Vision/Norms: {mxfp8_bytes / 1e9:.2f} GB | Total: {(bf16_bytes + mxfp8_bytes) / 1e9:.2f} GB",
        flush=True,
    )

    # Group tensors into ~4.8 GB shards
    shards: list[list[tuple[str, Path, int, int, str, list[int]]]] = []
    cur: list = []
    cur_sz = 0
    for item in plan:
        if cur and cur_sz + item[3] > SHARD_MAX_BYTES:
            shards.append(cur)
            cur = []
            cur_sz = 0
        cur.append(item)
        cur_sz += item[3]
    if cur:
        shards.append(cur)

    n_shards = len(shards)
    out_weight_map: dict[str, str] = {}
    total_size = 0
    print(f"Writing {n_shards} bit-exact safetensors shards to {OUT_DIR} ...", flush=True)

    # Keep open file handles cache (bounded by source file count, small)
    src_handles: dict[Path, object] = {}
    try:
        for idx, items in enumerate(shards, 1):
            shard_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            header: dict[str, dict] = {"__metadata__": {"format": "mlx", "hybrid_builder": "bonelli-bf16-mxfp8"}}
            offset = 0
            for k, spath, off, length, dtype, shape in items:
                header[k] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + length]}
                out_weight_map[k] = shard_name
                offset += length
                total_size += length
            hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
            # Pad header to 8-byte alignment
            pad = (8 - (len(hdr_bytes) % 8)) % 8
            if pad:
                hdr_bytes += b" " * pad

            with open(OUT_DIR / shard_name, "wb") as out_f:
                out_f.write(struct.pack("<Q", len(hdr_bytes)))
                out_f.write(hdr_bytes)
                for k, spath, off, length, dtype, shape in items:
                    sf = src_handles.get(spath)
                    if sf is None:
                        sf = open(spath, "rb")
                        src_handles[spath] = sf
                    sf.seek(off)
                    rem = length
                    while rem > 0:
                        chunk = sf.read(min(rem, 16 * 1024 * 1024))
                        if not chunk:
                            raise EOFError(f"Short read on {spath} for {k}")
                        out_f.write(chunk)
                        rem -= len(chunk)
            print(f"  [{idx:02d}/{n_shards:02d}] {shard_name} ({offset / 1e9:.2f} GB)", flush=True)
    finally:
        for fh in src_handles.values():
            try:
                fh.close()
            except Exception:
                pass

    # Write model.safetensors.index.json
    (OUT_DIR / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": out_weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Copy non-safetensors config/tokenizer files from Duckets and clean config.json quantization map
    for f in DUCK_DIR.iterdir():
        if f.name.endswith(".safetensors") or f.name == "model.safetensors.index.json" or f.name == "config.json":
            continue
        dst = OUT_DIR / f.name
        if f.is_dir():
            shutil.copytree(f, dst)
        else:
            shutil.copy2(f, dst)

    cfg = json.loads((DUCK_DIR / "config.json").read_text())
    q = cfg.get("quantization", {})
    # Remove per-layer affine overrides for gates that are now pure BF16
    new_q = {}
    for k, v in q.items():
        if k in bf16_map:
            continue
        new_q[k] = v
    cfg["quantization"] = new_q
    if "quantization_config" in cfg:
        cfg["quantization_config"] = new_q
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    dt = time.monotonic() - t0
    print(f"DONE in {dt:.1f}s -> {OUT_DIR} ({total_size / 1e9:.2f} GB, 646 layers in pure official BF16!)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

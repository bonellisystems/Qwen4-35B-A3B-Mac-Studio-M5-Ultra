#!/usr/bin/env python3
"""Build bonelli--Qwen4-35B-A3B-M5-BF16-AF8G64 via bit-exact safetensors byte transplant.

Zero-dependency (standard library only):
  - Transplants ALL 646 sensitive dense matrices (embed_tokens, lm_head, all 40 layers of
    Gated DeltaNet linear_attn, QSA self_attn + sparse indexer, HyperConnection mixers,
    MoE router gates, shared experts + gates, PLE key/value projections) as 100% BIT-EXACT
    unquantized official Alibaba BF16 bytes from Qwen/Qwen4-35B-A3B (no .scales/.biases).
  - Preserves ALL 248 routed/table modules (120 routed MoE switch_mlp blocks + 128 PLE
    n-gram shards) in native AF8G64 (8-bit affine, group_size=64; .weight U32, .scales BF16,
    .biases BF16) plus 333 BF16 vision_tower tensors and 248 norms/conv1d/scalars/PLE metadata
    from mlx-community/Qwen4-35B-A3B-8bit.
  - Verifies output shard headers, index, config.json, tensor counts, and bit-for-bit parity
    against both source checkpoints.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import time
from pathlib import Path

HOME = Path.home()
BF16_DIR = HOME / "models/qwen4/Qwen--Qwen4-35B-A3B"
AF8_DIR = HOME / "models/qwen4/mlx-community--Qwen4-35B-A3B-8bit"
OUT_DIR = HOME / "models/qwen4/bonelli--Qwen4-35B-A3B-M5-BF16-AF8G64"
SHARD_MAX_BYTES = 4_800_000_000  # ~4.5 GiB per safetensors shard

EXPECTED_SENSITIVE_COUNT = 646
EXPECTED_ROUTED_SWITCH_COUNT = 120
EXPECTED_NGRAM_SHARD_COUNT = 128
EXPECTED_QUANT_MODULES = EXPECTED_ROUTED_SWITCH_COUNT + EXPECTED_NGRAM_SHARD_COUNT  # 248
EXPECTED_VISION_COUNT = 333
EXPECTED_OTHER_COUNT = 248
EXPECTED_BASE_COUNT = (
    EXPECTED_SENSITIVE_COUNT + EXPECTED_QUANT_MODULES + EXPECTED_VISION_COUNT + EXPECTED_OTHER_COUNT
)  # 1,475
EXPECTED_TOTAL_TENSORS = EXPECTED_BASE_COUNT + 2 * EXPECTED_QUANT_MODULES  # 1,971


def read_st_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        return hdr, 8 + hdr_len


def hash_slice(fh, offset: int, length: int) -> bytes:
    fh.seek(offset)
    h = hashlib.blake2b(digest_size=32)
    rem = length
    while rem > 0:
        chunk = fh.read(min(rem, 16 * 1024 * 1024))
        if not chunk:
            raise EOFError(f"Short read while hashing slice at offset {offset} (remaining {rem})")
        h.update(chunk)
        rem -= len(chunk)
    return h.digest()


def verify_output(
    out_dir: Path,
    plan: list[tuple[str, Path, int, int, str, list[int]]],
    expected_total_size: int,
    bf16_map: dict[str, str],
) -> None:
    print("Running automated verification pass on output directory ...", flush=True)
    idx_path = out_dir / "model.safetensors.index.json"
    assert idx_path.is_file(), f"Missing {idx_path}"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map = idx_data["weight_map"]
    assert idx_data["metadata"]["total_size"] == expected_total_size, (
        f"Index total_size mismatch: {idx_data['metadata']['total_size']} != {expected_total_size}"
    )

    plan_by_key = {item[0]: item for item in plan}
    assert set(weight_map.keys()) == set(plan_by_key.keys()), "Index weight_map keys do not match plan"
    assert len(weight_map) == EXPECTED_TOTAL_TENSORS, (
        f"Expected {EXPECTED_TOTAL_TENSORS} total keys, got {len(weight_map)}"
    )

    scales_keys = [k for k in weight_map if k.endswith(".scales")]
    biases_keys = [k for k in weight_map if k.endswith(".biases")]
    base_keys = [k for k in weight_map if not k.endswith(".scales") and not k.endswith(".biases")]
    assert len(scales_keys) == EXPECTED_QUANT_MODULES, f"Expected {EXPECTED_QUANT_MODULES} .scales, got {len(scales_keys)}"
    assert len(biases_keys) == EXPECTED_QUANT_MODULES, f"Expected {EXPECTED_QUANT_MODULES} .biases, got {len(biases_keys)}"
    assert len(base_keys) == EXPECTED_BASE_COUNT, f"Expected {EXPECTED_BASE_COUNT} base keys, got {len(base_keys)}"

    # Verify sensitive modules have ONLY .weight (no .scales/.biases) and vision_tower count
    for base in bf16_map:
        assert f"{base}.weight" in weight_map, f"Missing BF16 weight {base}.weight"
        assert f"{base}.scales" not in weight_map, f"Unexpected .scales for BF16 module {base}"
        assert f"{base}.biases" not in weight_map, f"Unexpected .biases for BF16 module {base}"

    vision_keys = [k for k in weight_map if k.startswith("vision_tower.")]
    assert len(vision_keys) == EXPECTED_VISION_COUNT, f"Expected {EXPECTED_VISION_COUNT} vision keys, got {len(vision_keys)}"

    # Verify config.json quantization schema
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    for q_field in ("quantization", "quantization_config"):
        q = cfg.get(q_field)
        assert isinstance(q, dict), f"Missing or invalid {q_field} in config.json"
        assert q.get("group_size") == 64 and q.get("bits") == 8 and q.get("mode") == "affine", (
            f"Unexpected top-level {q_field}: {q.get('group_size')}, {q.get('bits')}, {q.get('mode')}"
        )
        dict_entries = [k for k, v in q.items() if isinstance(v, dict)]
        assert len(dict_entries) == EXPECTED_NGRAM_SHARD_COUNT, (
            f"Expected {EXPECTED_NGRAM_SHARD_COUNT} dict entries in {q_field}, got {len(dict_entries)}"
        )
        for k in dict_entries:
            assert "ngram_embedding.shards." in k, f"Unexpected dict entry in {q_field}: {k}"
            assert q[k] == {"group_size": 64, "bits": 8, "mode": "affine"}, f"Bad entry {k}: {q[k]}"

    # Verify required tokenizer / template files
    for req_file in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "chat_template.jinja"):
        assert (out_dir / req_file).is_file(), f"Missing required file: {req_file}"

    # Verify every shard header and bit-for-bit tensor parity against source checkpoints
    shard_files = sorted(out_dir.glob("model-*-of-*.safetensors"))
    assert shard_files, "No output safetensors shards found"
    seen_keys: set[str] = set()
    src_handles: dict[Path, object] = {}
    verified_bytes = 0
    try:
        for sf_path in shard_files:
            hdr, data_start = read_st_header(sf_path)
            tensor_keys = [k for k in hdr if k != "__metadata__"]
            with open(sf_path, "rb") as out_fh:
                out_fh.seek(0, 2)
                file_size = out_fh.tell()
                expected_off = 0
                for k in tensor_keys:
                    assert k not in seen_keys, f"Duplicate tensor key across shards: {k}"
                    assert weight_map[k] == sf_path.name, f"Index mismatch for {k}: {weight_map[k]} != {sf_path.name}"
                    seen_keys.add(k)
                    meta = hdr[k]
                    s, e = meta["data_offsets"]
                    assert s == expected_off, f"Non-contiguous offset for {k} in {sf_path.name}: {s} != {expected_off}"
                    length = e - s
                    expected_off = e

                    _, src_path, src_off, src_len, src_dtype, src_shape = plan_by_key[k]
                    assert meta["dtype"] == src_dtype, f"Dtype mismatch for {k}: {meta['dtype']} != {src_dtype}"
                    assert meta["shape"] == src_shape, f"Shape mismatch for {k}: {meta['shape']} != {src_shape}"
                    assert length == src_len, f"Length mismatch for {k}: {length} != {src_len}"

                    src_fh = src_handles.get(src_path)
                    if src_fh is None:
                        src_fh = open(src_path, "rb")
                        src_handles[src_path] = src_fh

                    out_digest = hash_slice(out_fh, data_start + s, length)
                    src_digest = hash_slice(src_fh, src_off, src_len)
                    assert out_digest == src_digest, f"Bit-for-bit parity failure for {k}"
                    verified_bytes += length
                assert data_start + expected_off == file_size, (
                    f"Shard size mismatch for {sf_path.name}: {data_start + expected_off} != {file_size}"
                )
    finally:
        for fh in src_handles.values():
            try:
                fh.close()
            except Exception:
                pass

    assert seen_keys == set(weight_map.keys()), "Missing tensors in output shards"
    assert verified_bytes == expected_total_size, f"Verified bytes mismatch: {verified_bytes} != {expected_total_size}"
    print(
        f"VERIFIED: {len(seen_keys)} total tensors ({len(base_keys)} base, {len(scales_keys)} .scales, "
        f"{len(biases_keys)} .biases), {len(bf16_map)} BF16 dense, {EXPECTED_QUANT_MODULES} AF8G64 modules, "
        f"{len(vision_keys)} vision BF16, {verified_bytes / 1e9:.2f} GB bit-for-bit identical.",
        flush=True,
    )


def main() -> int:
    t0 = time.monotonic()
    assert BF16_DIR.is_dir(), f"Missing {BF16_DIR}"
    assert AF8_DIR.is_dir(), f"Missing {AF8_DIR}"

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bf16_idx = json.loads((BF16_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    af8_idx = json.loads((AF8_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    # Identify all 646 sensitive non-MoE / non-PLE-ngram quantized matrices in AF8G64 source
    af8_scales = sorted(k[:-7] for k in af8_idx if k.endswith(".scales"))
    sensitive_bases = [k for k in af8_scales if "switch_mlp" not in k and "ngram_embedding" not in k]
    quant_kept_bases = [k for k in af8_scales if "switch_mlp" in k or "ngram_embedding" in k]
    assert len(sensitive_bases) == EXPECTED_SENSITIVE_COUNT, (
        f"Expected {EXPECTED_SENSITIVE_COUNT} sensitive modules, found {len(sensitive_bases)}"
    )
    assert len(quant_kept_bases) == EXPECTED_QUANT_MODULES, (
        f"Expected {EXPECTED_QUANT_MODULES} AF8G64 modules, found {len(quant_kept_bases)}"
    )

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

    # Build final tensor plan: (out_key, src_path, data_start, length, dtype, shape)
    drop_keys = set()
    for base in bf16_map:
        drop_keys.add(f"{base}.scales")
        drop_keys.add(f"{base}.biases")

    quant_kept_set = set(quant_kept_bases)
    plan: list[tuple[str, Path, int, int, str, list[int]]] = []
    bf16_dense_bytes = 0
    af8_kept_bytes = 0
    bf16_dense_count = 0
    af8_quant_tensor_count = 0
    vision_count = 0
    other_count = 0

    for k in sorted(af8_idx.keys()):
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
            bf16_dense_bytes += (e - s)
            bf16_dense_count += 1
        else:
            af = af8_idx[k]
            hdr, base_off = get_af8_meta(af)
            meta = hdr[k]
            s, e = meta["data_offsets"]
            base_name = k.rsplit(".", 1)[0]
            if base_name in quant_kept_set:
                expected_dtype = "U32" if k.endswith(".weight") else "BF16"
                assert meta["dtype"] == expected_dtype, f"Expected {expected_dtype} for {k}, got {meta['dtype']}"
                af8_quant_tensor_count += 1
            elif k.startswith("vision_tower."):
                assert meta["dtype"] == "BF16", f"Expected BF16 for vision tensor {k}, got {meta['dtype']}"
                vision_count += 1
            else:
                assert meta["dtype"] in ("BF16", "I64"), f"Unexpected dtype for {k}: {meta['dtype']}"
                other_count += 1
            plan.append((k, AF8_DIR / af, base_off + s, e - s, meta["dtype"], meta["shape"]))
            af8_kept_bytes += (e - s)

    assert bf16_dense_count == EXPECTED_SENSITIVE_COUNT
    assert af8_quant_tensor_count == 3 * EXPECTED_QUANT_MODULES
    assert vision_count == EXPECTED_VISION_COUNT
    assert other_count == EXPECTED_OTHER_COUNT
    assert len(plan) == EXPECTED_TOTAL_TENSORS

    print(
        f"Plan: {len(plan)} tensors ({bf16_dense_count} BF16 dense, {af8_quant_tensor_count} AF8G64 tensors, "
        f"{vision_count} vision BF16, {other_count} norms/conv1d/scalars) | "
        f"Transplanted BF16: {bf16_dense_bytes / 1e9:.2f} GB | "
        f"Preserved AF8G64/Vision/Norms: {af8_kept_bytes / 1e9:.2f} GB | "
        f"Total: {(bf16_dense_bytes + af8_kept_bytes) / 1e9:.2f} GB",
        flush=True,
    )

    # Group tensors into ~4.5 GiB shards
    shards: list[list[tuple[str, Path, int, int, str, list[int]]]] = []
    cur: list[tuple[str, Path, int, int, str, list[int]]] = []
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

    src_handles: dict[Path, object] = {}
    try:
        for idx, items in enumerate(shards, 1):
            shard_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            header: dict[str, dict] = {"__metadata__": {"format": "mlx", "hybrid_builder": "bonelli-bf16-af8g64"}}
            offset = 0
            for k, spath, off, length, dtype, shape in items:
                header[k] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + length]}
                out_weight_map[k] = shard_name
                offset += length
                total_size += length
            hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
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

    # Copy non-safetensors config/tokenizer/template files from AF8G64 source
    for f in AF8_DIR.iterdir():
        if (
            f.name.endswith(".safetensors")
            or f.name in ("model.safetensors.index.json", "config.json", ".cache", ".gitattributes")
        ):
            continue
        dst = OUT_DIR / f.name
        if f.is_dir():
            shutil.copytree(f, dst)
        else:
            shutil.copy2(f, dst)

    # Clean config.json quantization map: keep top-level AF8G64 + 128 ngram_embedding.shards.* entries only
    cfg = json.loads((AF8_DIR / "config.json").read_text(encoding="utf-8"))
    q = cfg.get("quantization", {})
    new_q = {}
    for k, v in q.items():
        if isinstance(v, dict) and k in bf16_map:
            continue
        new_q[k] = v
    cfg["quantization"] = new_q
    if "quantization_config" in cfg:
        cfg["quantization_config"] = new_q
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Verify everything written to disk
    verify_output(OUT_DIR, plan, total_size, bf16_map)

    dt = time.monotonic() - t0
    print(f"DONE in {dt:.1f}s -> {OUT_DIR} ({total_size / 1e9:.2f} GB, 646 layers in pure official BF16 + 248 AF8G64!)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

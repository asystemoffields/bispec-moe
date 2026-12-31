#!/usr/bin/env python3
"""Merge blk.48.* native MTP tensors from Qwen3-Next MTP-ONLY GGUF into trunk.gguf without duplicating token_embd/output."""
import argparse
import os
import struct
import sys

SCALAR_SZ = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
    10: 8, 11: 8, 12: 8,
}

# GGML type block sizes and byte sizes per block (only those present in Qwen3-Next GGUFs + common types)
GGML_TYPE_INFO = {
    0:  (1, 4),      # F32
    1:  (1, 2),      # F16
    2:  (32, 18),    # Q4_0
    3:  (32, 20),    # Q4_1
    6:  (32, 22),    # Q5_0
    7:  (32, 24),    # Q5_1
    8:  (32, 34),    # Q8_0
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    23: (256, 136),  # IQ4_XS
    30: (1, 2),      # BF16
}


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)


def write_str(f, b):
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def skip_val(f, t):
    if t == 8:
        read_str(f)
    elif t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in SCALAR_SZ:
            f.seek(SCALAR_SZ[et] * cnt, 1)
        else:
            for _ in range(cnt):
                skip_val(f, et)
    else:
        f.seek(SCALAR_SZ[t], 1)


def parse_gguf(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Bad magic in {path}: {magic}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kvs = []
        alignment = 32
        for _ in range(n_kv):
            k_start = f.tell()
            k = read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            v_start = f.tell()
            if k == b"general.alignment" and t == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(f, t)
            v_end = f.tell()
            f.seek(v_start)
            raw_val = f.read(v_end - v_start)
            kvs.append((k, t, raw_val))
        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            bs, tb = GGML_TYPE_INFO[tt]
            ne = 1
            for d in dims:
                ne *= d
            assert ne % bs == 0
            nbytes = (ne // bs) * tb
            tensors.append({
                "name": name,
                "dims": dims,
                "type": tt,
                "offset": off,
                "nbytes": nbytes,
                "src_path": path,
            })
        hdr_end = f.tell()
        data_offset = (hdr_end + alignment - 1) // alignment * alignment
        for t in tensors:
            t["abs_offset"] = data_offset + t["offset"]
    return ver, alignment, kvs, tensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunk", required=True)
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ver_t, align_t, kvs_t, tens_t = parse_gguf(args.trunk)
    ver_m, align_m, kvs_m, tens_m = parse_gguf(args.mtp)
    assert ver_t == 3 and ver_m == 3

    existing = {t["name"] for t in tens_t}
    added = [t for t in tens_m if t["name"].startswith(b"blk.48.") and t["name"] not in existing]
    assert len(added) > 0, "No blk.48.* tensors found to add!"
    print(f"Trunk tensors: {len(tens_t)} | Adding MTP blk.48.* tensors: {len(added)} ({sum(t['nbytes'] for t in added)/1048576:.2f} MiB)")

    # Update KVs: block_count -> 49, add nextn_predict_layers -> 1
    new_kvs = []
    has_nextn = False
    for k, t, raw_val in kvs_t:
        if k == b"qwen3next.block_count":
            old_v = struct.unpack("<I", raw_val)[0]
            assert old_v == 48, f"Unexpected block_count={old_v}"
            new_kvs.append((k, 4, struct.pack("<I", 49)))
        elif k == b"qwen3next.nextn_predict_layers":
            new_kvs.append((k, 4, struct.pack("<I", 1)))
            has_nextn = True
        else:
            new_kvs.append((k, t, raw_val))
    if not has_nextn:
        new_kvs.append((b"qwen3next.nextn_predict_layers", 4, struct.pack("<I", 1)))

    all_tensors = tens_t + added
    cur_off = 0
    for t in all_tensors:
        cur_off = (cur_off + align_t - 1) // align_t * align_t
        t["new_offset"] = cur_off
        cur_off += t["nbytes"]

    tmp_out = args.out + ".tmp"
    with open(tmp_out, "wb") as out, open(args.trunk, "rb") as ft, open(args.mtp, "rb") as fm:
        out.write(b"GGUF")
        out.write(struct.pack("<IQQ", 3, len(all_tensors), len(new_kvs)))
        for k, t, raw_val in new_kvs:
            write_str(out, k)
            out.write(struct.pack("<I", t))
            out.write(raw_val)
        for t in all_tensors:
            write_str(out, t["name"])
            out.write(struct.pack("<I", len(t["dims"])))
            out.write(struct.pack(f"<{len(t['dims'])}Q", *t["dims"]))
            out.write(struct.pack("<IQ", t["type"], t["new_offset"]))
        pos = out.tell()
        pad = (align_t - (pos % align_t)) % align_t
        if pad:
            out.write(b"\x00" * pad)
        data_start = out.tell()
        buf_sz = 16 * 1024 * 1024
        for t in all_tensors:
            target = data_start + t["new_offset"]
            cur = out.tell()
            if target > cur:
                out.write(b"\x00" * (target - cur))
            src = ft if t["src_path"] == args.trunk else fm
            src.seek(t["abs_offset"])
            rem = t["nbytes"]
            while rem > 0:
                chunk = src.read(min(buf_sz, rem))
                assert chunk, f"Unexpected EOF reading {t['name']}"
                out.write(chunk)
                rem -= len(chunk)
    os.replace(tmp_out, args.out)
    sz = os.path.getsize(args.out)
    print(f"Wrote {args.out}: {sz/1048576:.2f} MiB ({len(all_tensors)} tensors, {len(new_kvs)} KVs)")


if __name__ == "__main__":
    main()

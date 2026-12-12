#!/usr/bin/env python3
"""Read one /tmp/alchemist-capture-*.bin and replay its attention row against a double-precision reference."""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

D = 256
SLOTS = 16
CELLS = 2051
BLOCKS = 512
TOPK = 2048
PAGE = 4
Q8 = 34
CAND = 2 * (BLOCKS + 1) + 2
TRIG = {1: "partial", 2: "host", 4: "cells", 8: "cells-zero"}


def align(x: int) -> int:
    return (x + 255) & ~255


class Layout:
    def __init__(self, nq: int, hp: int, nkv: int, embd: int, hc: int, s: int, rows: int) -> None:
        self.at = 0
        self.o: dict[str, int] = {}
        self.n: dict[str, int] = {}
        self._take("meta", 128)
        self._take("cells", CELLS * 4)
        self._take("status", 4 * 4)
        self._take("cand", 2 * CAND * 4)
        self._take("qt", hp * D * 2)
        self._take("q", nq * 2 * D * 4)
        self._take("o16", nq * D * 2)
        self._take("o16_live", nq * D * 2)
        self._take("part", embd * 2)
        self._take("pex", embd * 2)
        self._take("kh", CELLS * nkv * D * 2)
        self._take("vh", CELLS * nkv * D * 2)
        self._take("khost", CELLS * nkv * Q8 * 8)
        self._take("vhost", CELLS * nkv * Q8 * 8)
        self._take("ptab", (rows // PAGE + 2) * 4)
        self._take("cellmap", CELLS * 4 * 4)
        self._take("merged", 2 * (BLOCKS + 1) * 4)
        self._take("blocks", (BLOCKS + 1) * 4)
        self._take("bscores", (BLOCKS + 1) * 4)
        self._take("rrow", hc * 4)
        self._take("srow", s * 4)
        self.total = align(self.at)

    def _take(self, name: str, n: int) -> None:
        self.at = align(self.at)
        self.o[name] = self.at
        self.n[name] = n
        self.at += n


def u16(data: bytes, off: int, count: int) -> np.ndarray:
    return np.frombuffer(data, dtype="<u2", count=count, offset=off)


def u32(data: bytes, off: int, count: int) -> np.ndarray:
    return np.frombuffer(data, dtype="<u4", count=count, offset=off)


def f32(data: bytes, off: int, count: int) -> np.ndarray:
    return np.frombuffer(data, dtype="<f4", count=count, offset=off)


def bad(u: np.ndarray) -> np.ndarray:
    return (u & 0x7C00) == 0x7C00


def classify(u: int) -> str:
    if (u & 0x7C00) != 0x7C00:
        return f"finite {np.frombuffer(struct.pack('<H', u), dtype='<f2')[0]:g}"
    return "NaN" if (u & 0x03FF) else "Inf"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    data = args.path.read_bytes()
    m = struct.unpack_from("<32I", data, 0)
    (magic, trigger, layer, mixer, row, dim, bits, ncells, pos0, rows, slot, nkv_row, max_ctx, npp, kv_cells, st_n0,
     st_n1, st_flags, st_inv, cell_bad, cell_zero, kv_bad, host_bad, attn, nq, hp, nkv, embd, hc, s_stride,
     lay_rows, _) = m
    if magic != 0x43415031:
        print(f"not a capture: magic 0x{magic:08x}")
        return 1
    lay = Layout(nq, hp, nkv, embd, hc, s_stride, lay_rows)
    if len(data) < lay.total:
        print(f"short file: {len(data)} < {lay.total}")
        return 1
    trig = " ".join(v for k, v in TRIG.items() if trigger & k) or f"0x{trigger:x}"
    print(f"trigger {trig}  layer {layer} {'attention' if attn else 'gdn'} {'moe' if mixer else 'mixer'}  row {row}")
    print(f"  first dim {dim} bits 0x{bits:04x} ({classify(bits)})  pos0 {pos0} slot {slot}  row nkv {nkv_row}  "
          f"ncells {ncells}  max_ctx {max_ctx}")
    print(f"  merge n0 {st_n0} n1 {st_n1} sorted {st_flags} first inversion 0x{st_inv:08x}  "
          f"cells past cache {cell_bad}  K/V bad {kv_bad}  host first 0x{host_bad:08x}")

    cells = u32(data, lay.o["cells"], CELLS)
    n = min(ncells, CELLS)
    c = cells[:n]
    if c.size:
        order = np.sort(c)
        dup = int(np.count_nonzero(order[1:] == order[:-1]))
        print(f"  cells: min {int(c.min())} max {int(c.max())} past the row {int(np.count_nonzero(c >= nkv_row))} "
              f"past the cache {int(np.count_nonzero(c >= max_ctx))} duplicates {dup}")
        badc = np.nonzero(c >= nkv_row)[0]
        if badc.size:
            print(f"  first cells past the row: {[(int(i), int(c[i])) for i in badc[:8]]}")

    part = u16(data, lay.o["part"], embd)
    pex = u16(data, lay.o["pex"], embd)
    for name, a in (("part", part), ("pex", pex)):
        b = np.nonzero(bad(a))[0]
        print(f"  {name}: {b.size} not finite"
              + (f", first {[(int(i), classify(int(a[i]))) for i in b[:4]]}" if b.size else ""))

    for name, dtype, count in (("qt", "<u2", hp * D), ("q", "<f4", nq * 2 * D), ("o16", "<u2", nq * D)):
        a = u16(data, lay.o[name], count) if dtype == "<u2" else f32(data, lay.o[name], count)
        if dtype == "<u2":
            print(f"  {name}: {int(np.count_nonzero(bad(a)))} not finite")
            if name == "o16":
                b = np.nonzero(bad(a))[0]
                print("  o16 non-finite:", [(int(i // D), int(i % D), classify(int(a[i]))) for i in b[:24]])
        else:
            print(f"  {name}: {int(np.count_nonzero(~np.isfinite(a)))} not finite")

    pre = u16(data, lay.o["o16"], nq * D)
    live = u16(data, lay.o["o16_live"], nq * D)
    diff = np.nonzero(pre != live)[0]
    print(f"  o16 pre/live differ at {diff.size} halfs; live non-finite {int(np.count_nonzero(bad(live)))}; first "
          f"{[(int(i // D), int(i % D), classify(int(pre[i])), classify(int(live[i]))) for i in diff[:12]]}")

    cellmap = u32(data, lay.o["cellmap"], CELLS * 4).reshape(CELLS, 4)[:n]
    flagged = cellmap[(cellmap[:, 3] & 0x1F) != 0]
    print(f"  cellmap: {len(flagged)} of {n} cells flagged; first "
          f"{[(int(x[0]), int(x[1]), int(x[2]), hex(int(x[3]) & 0x1F), int((x[3] >> 8) & 0xFFFF)) for x in flagged[:8]]}")

    kh = u16(data, lay.o["kh"], CELLS * nkv * D).reshape(CELLS, nkv, D)[:n]
    vh = u16(data, lay.o["vh"], CELLS * nkv * D).reshape(CELLS, nkv, D)[:n]
    qtv = u16(data, lay.o["qt"], hp * D).view(np.float16).astype(np.float64)
    qvv = f32(data, lay.o["q"], nq * 2 * D)
    print(f"  max |qt| {float(np.max(np.abs(qtv))):g}  max |q| {float(np.max(np.abs(qvv))):g}  "
          f"max |kh| {float(np.max(np.abs(kh.view(np.float16).astype(np.float64)))):g}  "
          f"max |vh| {float(np.max(np.abs(vh.view(np.float16).astype(np.float64)))):g}")
    kb = np.nonzero(bad(kh).reshape(n, -1).any(axis=1))[0] if n else np.array([], dtype=int)
    vb = np.nonzero(bad(vh).reshape(n, -1).any(axis=1))[0] if n else np.array([], dtype=int)
    print(f"  dumped K rows not finite: {kb.size}; V rows: {vb.size}"
          + (f"; first K cell index {int(kb[0])} dim {int(np.nonzero(bad(kh[kb[0]]))[1][0])}" if kb.size else ""))
    khb = u16(data, lay.o["khost"], CELLS * nkv * Q8 * 8).reshape(CELLS, nkv * Q8 * 8)[:n]
    vhb = u16(data, lay.o["vhost"], CELLS * nkv * Q8 * 8).reshape(CELLS, nkv * Q8 * 8)[:n]
    sb = 0
    for i in range(n):
        for j in range(0, nkv * Q8 * 8, Q8):
            scale = int(khb[i, j]) | (int(khb[i, j + 1]) << 8)
            if (scale & 0x7C00) == 0x7C00:
                sb += 1
    print(f"  dumped host Q8 scales not finite: {sb}")

    cand = u32(data, lay.o["cand"], 2 * CAND).reshape(2, CAND)
    for k in range(2):
        cn = int(cand[k, 0])
        blocks = cand[k, 2:2 + 2 * cn:2]
        inv = np.nonzero(blocks[1:] <= blocks[:-1])[0]
        print(f"  candidate list {k}: n {cn} sorted {inv.size == 0}"
              + (f", first inversion at {int(inv[0]) + 1}: {int(blocks[inv[0]])} -> {int(blocks[inv[0] + 1])}"
                 if inv.size else ""))

    for name, count in (("rrow", hc), ("srow", s_stride)):
        a = f32(data, lay.o[name], count)
        print(f"  {name}: {int(np.count_nonzero(~np.isfinite(a)))} not finite, max |x| "
              f"{float(np.nanmax(np.abs(a))) if count else 0:g}")

    if args.replay and attn:
        replay(data, lay, n, nq, hp, nkv)
    return 0


def replay(data: bytes, lay: Layout, n: int, nq: int, hp: int, nkv: int) -> None:
    qt = u16(data, lay.o["qt"], hp * D).reshape(D, hp)
    gates = f32(data, lay.o["q"], nq * 2 * D).reshape(nq, 2 * D)
    out = u16(data, lay.o["o16"], nq * D).reshape(nq, D)
    live = u16(data, lay.o["o16_live"], nq * D).reshape(nq, D)
    kh = u16(data, lay.o["kh"], CELLS * nkv * D).reshape(CELLS, nkv, D)[:n]
    vh = u16(data, lay.o["vh"], CELLS * nkv * D).reshape(CELLS, nkv, D)[:n]
    gqa = nq // nkv
    qf = qt.view(np.float16).astype(np.float64)
    kf = kh.view(np.float16).astype(np.float64)
    vf = vh.view(np.float16).astype(np.float64)
    of = out.view(np.float16).astype(np.float64)
    lf = live.view(np.float16).astype(np.float64)
    worst = 0.0
    worst_live = 0.0
    bad_rows = []
    for h in range(nq):
        kvh = h // gqa
        slot = kvh * SLOTS + (h % gqa)
        q = qf[:, slot]
        dot = kf[:, kvh, :] @ q
        if not np.all(np.isfinite(dot)):
            bad_rows.append((h, "scores"))
            continue
        mx = float(np.max(dot)) if n else 0.0
        e = np.exp(dot - mx)
        s = float(np.sum(e))
        acc = e @ vf[:, kvh, :] / s
        gate = 1.0 / (1.0 + np.exp(-gates[h, D:]))
        ref = acc * gate
        if not np.all(np.isfinite(ref)):
            bad_rows.append((h, "reference"))
            continue
        ofh = of[h]
        nf = ~np.isfinite(ofh)
        if nf.any():
            print(f"  head {h}: o16 non-finite {int(nf.sum())}, dims {np.nonzero(nf)[0][:8].tolist()}; "
                  f"reference max |x| {float(np.max(np.abs(ref))):g}; fp16 of that dim "
                  f"{[classify(int(out[h, d])) for d in np.nonzero(nf)[0][:4]]}")
        finite = ~nf
        if finite.any():
            err = np.max(np.abs(ref[finite] - ofh[finite])) / max(1e-30, np.max(np.abs(ref[finite])))
            worst = max(worst, float(err))
        lfh = lf[h]
        lfin = np.isfinite(lfh)
        if lfin.any():
            lerr = np.max(np.abs(ref[lfin] - lfh[lfin])) / max(1e-30, np.max(np.abs(ref[lfin])))
            worst_live = max(worst_live, float(lerr))
        if h < 2:
            print(f"  head {h}: ref {ref[:6]}  pre {ofh[:6]}  live {lfh[:6]}")
    fin = np.isfinite(of) | np.isfinite(lf)
    print(f"  replay: {nq} heads, pre error {worst:.2e}, live error {worst_live:.2e}; non-finite reference heads "
          f"{bad_rows[:4]}; max |o16| {float(np.max(np.abs(np.concatenate([of[fin], lf[fin]])))):g}")


if __name__ == "__main__":
    raise SystemExit(main())

"""Positions from Stockfish .binpack training files (for example the Leela-derived sets Stockfish trains on).

    python -m chesster.binpack_data --binpack a.binpack [b.binpack ...] --out data/binpack_x.pt [--max-rows N] [--every K]

The file format is read by the Rust tool `training/binpack-dump` (a thin wrapper over the `sfbinpack` crate, the Rust port of
Stockfish's own reader; GPL-3.0, so it is a separate program and is not linked into the engine). Build it once:
    cargo build --release --manifest-path training/binpack-dump/Cargo.toml
It prints `fen;uci;score;ply;result` per position; this module turns the rows into the trainer's layout:
  idx (32 x int16), x (castling / en-passant byte), y (win probability from the score), pol (the move stored with the
  position, 4096 indexing), res (game result for the side to move: 1, 0.5, 0), ply.
Score: Stockfish's internal units (about 2.57 per UCI centipawn, fitted against Stockfish 19), side to move's view;
y = sigmoid(clip(score) / --scale). Rows with |score| >= --max-score are
dropped (mate and tablebase scores), unless --keep-mates clips them to +-MATE_CP.
Split: validation rows are chosen by crc32 of the position (1 in --val-every), so a position is never on both sides. The
rows of one game are neighbours in a binpack, so near-duplicates of a validation position can still sit in train.
No quiet filter here: use data.quiet_mask on the result as for the other sets. No legal-move masks.
"""
import argparse
import os
import subprocess
import zlib

import numpy as np
import torch

from .data import MATE_CP, fast_extra, fast_row

CLIP = 1500 * 2.57  # Lichess labels are clipped at 1500 cp; binpack units are about 2.57 per cp

TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "binpack-dump", "target", "release",
                    "binpack-dump.exe" if os.name == "nt" else "binpack-dump")


def parse_line(line, scale=1028.0, max_score=10000, keep_mates=False):
    """One dump row -> (idx, x, y, pol, res, ply), or None when the row is dropped."""
    fen, uci, score, ply, result = line.rstrip("\n").split(";")
    score = int(score)
    if abs(score) >= max_score:
        if not keep_mates:
            return None
        z = (MATE_CP if score > 0 else -MATE_CP) / 400.0  # the mate label of the Lichess sets, beyond the clip
    else:
        z = max(-CLIP, min(CLIP, score)) / scale
    idx, pol, _ = fast_row(fen, uci)
    y = 1.0 / (1.0 + np.exp(-z))
    return idx, fast_extra(fen), y, pol, (int(result) + 1) / 2.0, int(ply)


def rows(paths, max_rows=None, every=1, tool=TOOL, **kw):
    """Yield parsed rows from the dump tool's output."""
    if not os.path.exists(tool):
        raise FileNotFoundError(f"{tool}: build it with cargo build --release --manifest-path training/binpack-dump/Cargo.toml")
    cmd = [tool, "--every", str(every)] + list(paths)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    n = 0
    try:
        for line in p.stdout:
            r = parse_line(line, **kw)
            if r is None:
                continue
            yield r
            n += 1
            if max_rows and n >= max_rows:
                break
    finally:
        p.stdout.close()
        p.wait()


DTYPES = (np.int16, np.uint8, np.float32, np.int64, np.float32, np.int16)  # idx, x, y, pol, res, ply


class _Cols:
    """Rows collected into numpy blocks of `step` rows (a Python list per row would need several times the RAM)."""

    def __init__(self, step=1_000_000):
        self.step, self.n, self.done = step, 0, [[] for _ in DTYPES]
        self._new()

    def _new(self):
        self.cur = [np.empty((self.step, 32) if i == 0 else self.step, dtype=t) for i, t in enumerate(DTYPES)]

    def add(self, row):
        for c, v in zip(self.cur, row):
            c[self.n] = v
        self.n += 1
        if self.n == self.step:
            for d, c in zip(self.done, self.cur):
                d.append(c)
            self.n = 0
            self._new()

    def arrays(self):
        return [np.concatenate(d + [c[:self.n]]) for d, c in zip(self.done, self.cur)]


def build(paths, out, max_rows=None, every=1, val_every=50, **kw):
    cols = {"tr_": _Cols(), "va_": _Cols(100_000)}
    for r in rows(paths, max_rows, every, **kw):
        cols["va_" if zlib.crc32(r[0].tobytes() + bytes([r[1]])) % val_every == 0 else "tr_"].add(r)
    d = {}
    for p, c in cols.items():
        for name, a in zip(("idx", "x", "y", "pol", "res", "ply"), c.arrays()):
            d[p + name] = torch.from_numpy(a)
    d["va_legal"] = torch.zeros(0, 4096, dtype=torch.bool)
    torch.save(d, out + ".tmp")
    os.replace(out + ".tmp", out)
    return len(d["tr_y"]), len(d["va_y"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--binpack", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--every", type=int, default=1, help="keep one position in K")
    p.add_argument("--val-every", type=int, default=50, help="1 position in N goes to validation")
    p.add_argument("--scale", type=float, default=1028.0,
                   help="y = sigmoid(score / scale); 1028 = 400 x 2.57 matches the cp/400 Lichess labels (410 before 2026-11-15)")
    p.add_argument("--max-score", type=int, default=10000, help="drop rows with |score| at or above this")
    p.add_argument("--keep-mates", action="store_true")
    a = p.parse_args()
    tr, va = build(a.binpack, a.out, a.max_rows, a.every, a.val_every, scale=a.scale, max_score=a.max_score,
                   keep_mates=a.keep_mates)
    print(f"{tr} train / {va} validation rows -> {a.out}")


if __name__ == "__main__":
    main()

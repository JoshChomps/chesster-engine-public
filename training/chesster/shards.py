"""Row shards written by `training/binpack-dump` (binary `binpack-shards`): the data path for training on hundreds of millions
of positions. A shard is a numpy .npy file of fixed 72-byte rows, opened memory-mapped, so a set far larger
than RAM can be trained on.

    cargo build --release --manifest-path training/binpack-dump/Cargo.toml
    training/binpack-dump/target/release/binpack-shards --out data/shards/t60 --every 3 FILE.binpack     # writes train_*.npy, val_*.npy
    python -m chesster.shards info data/shards/t60

Score units: binpack scores are Stockfish internal units, about 2.57 per UCI centipawn (fitted against Stockfish 19 on the
same positions). The trainer's other sets use y = sigmoid(cp / 400), so the default scale here is
400 x 2.57 = 1028, which makes the targets comparable to the Lichess sets.
"""
import json
import os
import sys
import threading

import numpy as np
import torch

ROW = np.dtype([("idx", "<i2", (32,)), ("score", "<i2"), ("pol", "<u2"), ("ply", "<u2"), ("x", "u1"), ("flags", "u1")])
assert ROW.itemsize == 72
SCALE = 1028.0
CLIP = 1500 * 2.57  # the Lichess labels are clipped at 1500 cp; same here, in binpack units


def manifest(d):
    return json.load(open(os.path.join(d, "manifest.json")))


def open_rows(d, split="train"):
    """Memory-mapped arrays of one split, in file order."""
    return [np.load(os.path.join(d, f["file"]), mmap_mode="r") for f in manifest(d)[split] if f["rows"]]


def targets(score, scale=SCALE):
    s = torch.from_numpy(np.array(score, dtype=np.float32)).clamp(-CLIP, CLIP)
    return torch.sigmoid(s / scale)


def to_tensors(rows, scale=SCALE, dev="cpu"):
    """A structured row array -> the trainer's columns (idx, x, y, pol, res, quiet)."""
    f = torch.from_numpy(np.ascontiguousarray(rows["flags"])).to(dev)
    return dict(idx=torch.from_numpy(np.ascontiguousarray(rows["idx"])).to(dev),
                x=torch.from_numpy(np.ascontiguousarray(rows["x"])).to(dev),
                y=targets(rows["score"], scale).to(dev),
                pol=torch.from_numpy(rows["pol"].astype(np.int64)).to(dev),
                res=((f & 3).float() / 2).to(dev),
                quiet=((f & 12) == 0).to(dev))


def board_of(idx, x):
    """The position of one row, side to move = White (rows are stored in the side-to-move view), with castling and the
    en-passant square from the x byte. Enough for legal moves; move counters are not stored."""
    import chess

    b = chess.Board(None)
    for f in idx:
        if f >= 768:
            break
        plane, sq = divmod(int(f), 64)
        b.set_piece_at(sq, chess.Piece(plane % 6 + 1, chess.WHITE if plane < 6 else chess.BLACK))
    rights = ""
    for bit, (ch, col, sq_k, sq_r) in enumerate((("K", chess.WHITE, 4, 7), ("Q", chess.WHITE, 4, 0),
                                                 ("k", chess.BLACK, 60, 63), ("q", chess.BLACK, 60, 56))):
        if x >> bit & 1 and b.piece_at(sq_k) == chess.Piece(chess.KING, col) and b.piece_at(sq_r) == chess.Piece(chess.ROOK, col):
            rights += ch
    b.set_castling_fen(rights or "-")
    if x >> 4:
        b.ep_square = 40 + (x >> 4) - 1  # the pawn just pushed stands on rank 5 from this side's view; ep square on rank 6
    return b


def validation(d, max_rows=1_000_000, scale=SCALE, n_legal=20_000):
    """The validation split as a dict in the layout train.evaluate expects; the first `n_legal` rows get legal-move masks
    (rebuilt from the stored position) so policy top-1 / top-3 are reported."""
    from .model import legal_mask

    rows = np.concatenate([a[: max_rows] for a in open_rows(d, "val")])[:max_rows]
    t = to_tensors(rows, scale)
    legal = [legal_mask(board_of(r["idx"], int(r["x"]))) for r in rows[:n_legal]]
    return dict(va_idx=t["idx"], va_x=t["x"], va_y=t["y"], va_pol=t["pol"], va_res=t["res"], va_quiet=t["quiet"],
                va_legal=torch.from_numpy(np.stack(legal)) if legal else torch.zeros(0, 4096, dtype=torch.bool))


class Stream:
    """Training batches from shards, shuffled in two stages: blocks of `block` consecutive rows are visited in a random order
    (seeded by epoch), `group` blocks at a time are read into memory, shuffled together and cut into batches. The next group
    is read in a background thread while the GPU trains on the current one. Deterministic for a given (seed, epoch), so a run
    resumes at the exact batch (`start`). Rows of one game sit close together in a binpack; sampling with --every K when the
    shards are written, plus mixing `group` random blocks from across the files, keeps a batch from being one game.
    `quiet`: use only rows not in check and whose move is not a capture."""

    def __init__(self, d, bs, block=1 << 20, group=8, quiet=False, scale=SCALE):
        quiet = quiet and not manifest(d)["quiet"]  # shards written with --quiet hold only quiet rows: no need to count them
        self.arrays, self.bs, self.group, self.quiet, self.scale = open_rows(d, "train"), bs, group, quiet, scale
        self.blocks = [(a, s, min(s + block, len(arr))) for a, arr in enumerate(self.arrays) for s in range(0, len(arr), block)]
        self.rows = sum(len(a) for a in self.arrays)
        if quiet:  # count quiet rows once per block so steps per epoch are exact
            self.sizes = [int(((self.arrays[a][s:e]["flags"] & 12) == 0).sum()) for a, s, e in self.blocks]
        else:
            self.sizes = [e - s for _, s, e in self.blocks]

    def _groups(self, ep, seed):
        order = np.random.default_rng(seed * 1000 + ep).permutation(len(self.blocks))
        return [order[i:i + self.group] for i in range(0, len(order), self.group)]

    def steps(self, ep, seed):
        return sum(sum(self.sizes[b] for b in g) // self.bs for g in self._groups(ep, seed))

    def _load(self, g, ep, seed, gi):
        rows = np.concatenate([self.arrays[a][s:e] for a, s, e in (self.blocks[b] for b in sorted(g))])
        if self.quiet:
            rows = rows[(rows["flags"] & 12) == 0]
        perm = np.random.default_rng((seed * 1000 + ep) * 100003 + gi).permutation(len(rows))
        return rows[perm]

    def batches(self, ep, seed, dev, start=0):
        """Yields dicts of device tensors (idx, x, y, pol, res) for batches start.. of this epoch."""
        groups, done, pending = self._groups(ep, seed), 0, None
        plan = []
        for gi, g in enumerate(groups):
            n = sum(self.sizes[b] for b in g) // self.bs
            if done + n > start:
                plan.append((gi, g, max(0, start - done)))
            done += n

        def fetch(k):
            gi, g, _ = plan[k]
            box = {}

            def run():
                try:
                    box["rows"] = self._load(g, ep, seed, gi)
                except BaseException as e:  # re-raised on the main thread below (was an opaque KeyError: 'rows')
                    box["err"] = e
            th = threading.Thread(target=run, daemon=True)
            th.start()
            return th, box
        if plan:
            pending = fetch(0)
        for k, (gi, g, skip) in enumerate(plan):
            th, box = pending
            th.join()
            if "err" in box:
                raise RuntimeError(f"loading shard group {plan[k][0]} failed") from box["err"]
            rows = box["rows"]
            pending = fetch(k + 1) if k + 1 < len(plan) else None
            t = to_tensors(rows[: len(rows) // self.bs * self.bs], self.scale, dev)
            for i in range(skip, len(rows) // self.bs):
                sl = slice(i * self.bs, (i + 1) * self.bs)
                yield {k2: t[k2][sl] for k2 in ("idx", "x", "y", "pol", "res")}


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "info":
        sys.exit(__doc__)
    d = sys.argv[2]
    m = manifest(d)
    print(json.dumps({k: v for k, v in m.items() if k not in ("train", "val")}, indent=1))
    a = open_rows(d)[0][:200_000]
    f = a["flags"]
    print(f"first 200k train rows: result loss/draw/win {np.bincount(f & 3, minlength=3) / len(a)}, in check {((f >> 2) & 1).mean():.3f}, "
          f"capture {((f >> 3) & 1).mean():.3f}, |score| median {np.median(np.abs(a['score'].astype(int)))}, "
          f"mean y {targets(a['score']).mean():.3f}")


if __name__ == "__main__":
    main()

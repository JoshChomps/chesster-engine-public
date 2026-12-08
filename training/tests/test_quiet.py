"""The quiet filter (data.quiet_mask) must agree with python-chess: not in check and the move is not a capture.

    python tests/test_quiet.py
"""
import os
import random
import sys

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chesster.data import _quiet_chunk  # noqa: E402
from chesster.model import move_index, piece_indices  # noqa: E402


def main(n=3000):
    rng = random.Random(3)
    idx, pol, truth = [], [], []
    while len(idx) < n:
        b = chess.Board()
        for _ in range(rng.randint(0, 100)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(rng.choice(ms))
        ms = list(b.legal_moves)
        if not ms:
            continue
        m = rng.choice(ms)
        idx.append(piece_indices(b))
        pol.append(move_index(m, b.turn == chess.BLACK))
        truth.append(not b.is_check() and not b.is_capture(m))
    got = _quiet_chunk((np.stack(idx), np.array(pol)))
    bad = int((got != np.array(truth)).sum())
    print(f"{bad} mismatches in {n} random positions (quiet share {got.mean():.3f})")
    assert bad == 0
    print("OK")


if __name__ == "__main__":
    main()

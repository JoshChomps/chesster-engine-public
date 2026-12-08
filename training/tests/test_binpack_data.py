"""binpack rows -> trainer rows. Run: python tests/test_binpack_data.py
Part 1 needs nothing. Part 2 runs only if training/binpack-dump is built and the sfbinpack sample file is in the cargo registry."""
import glob
import os
import sys

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chesster import binpack_data as bd  # noqa: E402
from chesster.data import fast_extra, fast_row  # noqa: E402

# 1. parse_line: view, result, score mapping, mate filter, castling in standard UCI
r = bd.parse_line("1q5b/1r5k/4p2p/1b2P1pN/2Pp4/6PP/1n4B1/1Q2B1K1 b - - 0 35;d4d3;254;69;-1\n")
idx, x, y, pol, res, ply = r
ref_idx, ref_pol, _ = fast_row("1q5b/1r5k/4p2p/1b2P1pN/2Pp4/6PP/1n4B1/1Q2B1K1 b - - 0 35", "d4d3")
assert np.array_equal(idx, ref_idx) and pol == ref_pol
assert res == 0.0 and ply == 69 and 0.55 < y < 0.57, (res, ply, y)  # sigmoid(254/1028) = 0.561
f, t = divmod(pol, 64)  # Black to move: squares are mirrored into the mover's view
assert chess.square_name(f ^ 56) == "d4" and chess.square_name(t ^ 56) == "d3"
assert bd.parse_line("8/8/8/8/8/5k2/6q1/7K w - - 0 1;h1g2;-31990;90;-1\n") is None
kept = bd.parse_line("8/8/8/8/8/5k2/6q1/7K w - - 0 1;h1g2;-31990;90;-1\n", keep_mates=True)
assert kept is not None and kept[2] < 0.01
fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
c = bd.parse_line(fen + ";e1g1;0;10;0\n")
assert c[1] == fast_extra(fen) == 15 and c[2] == 0.5 and c[4] == 0.5 and divmod(c[3], 64) == (chess.E1, chess.G1)
print("parse_line ok")

# 2. the real reader on the sample shipped with the crate
sample = glob.glob(os.path.expanduser("~/.cargo/registry/src/*/sfbinpack-*/test/ep1.binpack"))
if os.path.exists(bd.TOOL) and sample:
    got = list(bd.rows([sample[-1]]))
    assert len(got) == 3 and [g[5] for g in got] == [68, 69, 70], got
    assert [divmod(g[3], 64) for g in got][0] == (chess.C2, chess.C4)
    out = os.path.join(os.environ.get("TEMP", "/tmp"), "chesster_binpack_test.pt")
    tr, va = bd.build([sample[-1]], out, val_every=10**9)
    assert tr + va == 3
    os.remove(out)
    print("reader ok: 3 rows from", os.path.basename(sample[-1]))
else:
    print("reader part skipped (tool not built or sample missing)")

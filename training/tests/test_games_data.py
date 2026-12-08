"""chesster.games_data: counters, repetition, eval alignment, result view, split by game, resumable build.

    python tests/test_games_data.py
"""
import glob
import io
import math
import os
import sys
import tempfile

import chess
import chess.pgn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chesster import games_data as gd  # noqa: E402
from chesster.data import cp_to_prob, fast_row  # noqa: E402

ALL = dict(require_eval=False, keep_mates=False, quiet=False, skip_plies=0, min_plies=0, every=1, min_elo=0, no_bullet=True)


def pgn(moves, result="1/2-1/2", extra=""):
    return f'[Event "t"]\n[Result "{result}"]\n{extra}\n{moves} {result}\n\n'


def reference(text):
    """Independent recount: halfmove clock by hand from the moves, repetition by 4-field FEN with legal en passant."""
    g = chess.pgn.read_game(io.StringIO(text))
    b, hm, seen, out = g.board(), 0, {}, []
    for mv in g.mainline_moves():
        key = " ".join(b.fen(en_passant="legal").split()[:4])
        out.append((min(hm, 100), min(seen.get(key, 0), 2), b.ply()))
        seen[key] = seen.get(key, 0) + 1
        hm = 0 if b.is_capture(mv) or b.piece_type_at(mv.from_square) == chess.PAWN else hm + 1
        b.push(mv)
    return out


def check_counters(text):
    rows, _ = gd.game_rows(text, ALL)
    ref = reference(text)
    assert len(rows) == len(ref), (len(rows), len(ref))
    for r, (hm, rep, ply) in zip(rows, ref):
        assert (r[2], r[3], r[4]) == (hm, rep, ply), ((r[2], r[3], r[4]), (hm, rep, ply))
    return rows


def test_threefold():
    shuffle = "1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 5. Nf3 Nf6 6. Ng1 Ng8"
    rows = check_counters(pgn(shuffle))
    assert [r[3] for r in rows[:4]] == [0, 0, 0, 0] and rows[4][3] == 1 and rows[8][3] == 2, [r[3] for r in rows]
    assert max(r[2] for r in rows) == 11


def test_fifty_moves():
    # 1. e4 e5, then 60 moves of knight shuffling with no pawn move or capture: the counter passes 100 and is capped
    seq = ["Nf3 Nf6", "Ng1 Ng8", "Nc3 Nc6", "Nb1 Nb8"]
    moves = "1. e4 e5 " + " ".join(f"{i + 2}. {seq[i % 4]}" for i in range(60))
    rows = check_counters(pgn(moves))
    assert max(r[2] for r in rows) == 100 and rows[-1][3] == 2


def test_real_games():
    files = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "out", "*.pgn")))[:3]
    n = 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for text in gd.split_games(fh):
                g = chess.pgn.read_game(io.StringIO(text))
                if "FEN" in g.headers or g.headers.get("Result") not in gd.RESULT:
                    continue
                check_counters(text)
                n += 1
    print(f"  real games checked: {n} from {len(files)} files")


def test_eval_alignment_and_result():
    text = pgn("1. e4 { [%eval 0.3] } 1... e5 { [%eval 0.2] } 2. Nf3 { [%eval #-2] } 2... Nc6 { [%eval -1.5] } 3. Bb5", "0-1")
    rows, _ = gd.game_rows(text, dict(ALL, require_eval=True))
    # start position: no eval yet -> skipped; after 1.e4 (Black to move): +30 for White -> Black's view -30;
    # after 1...e5 (White): +20; after 2.Nf3: mate label dropped; after 2...Nc6 (White to move): -150
    assert [r[4] for r in rows] == [1, 2, 4], [r[4] for r in rows]
    for r, cp in zip(rows, (-30, 20, -150)):
        assert math.isclose(r[6], float(cp_to_prob(cp)), rel_tol=1e-6), (r, cp)
    assert [r[5] for r in rows] == [1.0, 0.0, 0.0]  # 0-1: Black to move wins
    b = chess.Board()
    b.push_san("e4")
    assert rows[0][7] == fast_row(b.fen(), "e7e5")[1]  # move played, side-to-move view
    rows_m, _ = gd.game_rows(text, dict(ALL, require_eval=True, keep_mates=True))
    assert [r[4] for r in rows_m] == [1, 2, 3, 4]


def test_filters():
    short = pgn("1. e4 e5 2. Nf3", "1-0")
    assert gd.game_rows(short, dict(ALL, min_plies=20))[0] == []
    bullet = pgn("1. e4 e5 2. Nf3 Nc6", "1-0", '[TimeControl "60+0"]')
    assert gd.game_rows(bullet, ALL)[0] == []
    assert gd.game_rows(pgn("1. e4 e5", "*"), ALL)[0] == []
    assert gd.is_bullet("180+0") is False and gd.is_bullet("120+1") is True and gd.is_bullet("60+1") is True


def test_build_split_and_resume():
    texts = []
    for i in range(40):
        seq = ["Nf3 Nf6", "Nc3 Nc6", "g3 g6", "b3 b6", "d4 d5", "e4 e6"]
        moves = " ".join(f"{j + 1}. {seq[(i + j) % 6]}" for j in range(6))
        texts.append(pgn(f"1. a3 a6 2. h3 h6 {moves.replace('1. ', '3. ', 1)}", "1-0"))
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "g.pgn")
        open(src, "w").write("".join(texts))
        out = os.path.join(d, "g.pt")
        m = gd.build([src], out, ALL, procs=1, shard_games=10, batch=7)
        n = len(m["tr_idx"]) + len(m.get("va_idx", []))
        assert n > 0 and m["meta"]["stats"]["games_read"] == 40
        # resume: a second run on the same out reads nothing new and gives the same rows
        m2 = gd.build([src], out, ALL, procs=1, shard_games=10, batch=7)
        assert len(m2["tr_idx"]) == len(m["tr_idx"])


def test_quiet_filter():
    # exd5 (ply 2) and Qxd5 (ply 3) are both captures; ply 0, 1 and 4 remain
    q = gd.game_rows(pgn("1. e4 d5 2. exd5 Qxd5 3. Nc3 Qa5", "1-0"), dict(ALL, quiet=True))[0]
    assert [r[4] for r in q] == [0, 1, 4, 5], [r[4] for r in q]


def test_adapt_and_counter_inputs():
    """Game dataset -> trainer layout -> 792 dense inputs with the right bucket and repetition columns (no training)."""
    import torch

    from chesster.model import EXTRA, PAD, ChessNet, counter_byte

    shuffle = " ".join(f"{i + 2}. {['Nf3 { [%eval 0.1] } Nf6', 'Ng1 Ng8'][i % 2]}" for i in range(14))
    text = pgn("1. e4 { [%eval 0.2] } e5 " + shuffle, "1/2-1/2")
    rows, _ = gd.game_rows(text, dict(ALL, require_eval=False))
    d = {**gd._to_tensors(rows, "tr_"), **gd._to_tensors(rows, "va_")}
    d["tr_y"][::2] = float("nan")  # some rows unlabelled: adapt drops them
    n_lab = int((~torch.isnan(d["tr_y"])).sum())
    hm, rep = d["tr_hm"].clone(), d["tr_rep"].clone()
    keep = ~torch.isnan(d["tr_y"])
    d = gd.adapt(d)
    assert len(d["tr_idx"]) == n_lab and "tr_pol" in d and "tr_c" in d and "tr_hm" not in d
    assert torch.equal(d["tr_c"], counter_byte(hm[keep], rep[keep]))
    net = ChessNet((64, 32, 32), "hidden", 32, extra=True, counters=True)
    x = net.features(d["tr_idx"], d["tr_x"], d["tr_c"])
    assert x.shape[1] == PAD + EXTRA + 12
    base = PAD + EXTRA
    for i in range(len(x)):
        b = min(int(hm[keep][i]) // 10, 9)
        r = min(int(rep[keep][i]), 2)
        assert x[i, base:base + 10].tolist() == [1.0 if j == b else 0.0 for j in range(10)]
        assert x[i, base + 10:].tolist() == [float(r == 1), float(r == 2)]
    assert int(rep[keep].max()) >= 1  # the shuffle repeats, so the repetition columns were exercised


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL PASSED")

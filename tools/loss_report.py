"""Where and how Chesster loses: reads gauntlet PGNs (fastchess, with "{score/depth time}" comments) and finds, in every game,
the Chesster move that cost the most win probability, judged by the opponent's own evaluation before and after it.

    python tools/loss_report.py results/NAME/A/games.pgn [--engine chesster] [--fens flaws.epd]

Per decisive error it records the game phase (piece count, as in the trainer), move number, Chesster's own view (did it see the
problem: our eval said we were fine while the opponent's said we were lost = an evaluation blind spot; both agreed = we walked into
it knowingly or were already worse), queens on/off, material balance and time used. Also: won positions not converted.
Opponent evals come from Stockfish at UCI_LimitStrength, which plays weakened moves but reports its own search score; read them as
rough. --fens writes the position before each costly move (EPD with the move played) as a test set of our flaws.
"""
import argparse
import collections
import math
import re

import chess
import chess.pgn

SCORE = re.compile(r"^([+-])(M?)(\d+(?:\.\d+)?)/(\d+)\s+([\d.]+)s")


def cp_of(comment):
    """Score in centipawns from the mover's view, depth, seconds; None if no score."""
    m = SCORE.match(comment.strip())
    if not m:
        return None
    sign = 1 if m.group(1) == "+" else -1
    cp = 3000 if m.group(2) else float(m.group(3)) * 100
    return sign * min(cp, 3000), int(m.group(4)), float(m.group(5))


def wp(cp):
    return 1 / (1 + 10 ** (-cp / 400))


def phase(board):
    n = len(board.piece_map())
    return "opening" if n >= 26 else "middlegame" if n >= 14 else "endgame"


def material(board, color):
    v = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    return sum(v.get(p.piece_type, 0) * (1 if p.color == color else -1) for p in board.piece_map().values())


def kind(board):
    """Rough material type of the position: what is left besides kings and pawns."""
    pcs = collections.Counter(p.piece_type for p in board.piece_map().values() if p.piece_type not in (chess.KING, chess.PAWN))
    if not pcs:
        return "pawn ending"
    if pcs[chess.QUEEN]:
        return "queens on"
    if set(pcs) == {chess.ROOK}:
        return "rook ending"
    if chess.ROOK in pcs:
        return "rooks + minors"
    return "minor pieces"


def analyse(game, me):
    white = game.headers.get("White") == me
    if not white and game.headers.get("Black") != me:
        return None
    opp = game.headers["Black"] if white else game.headers["White"]
    mycol = chess.WHITE if white else chess.BLACK
    res = game.headers.get("Result")
    pts = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(res)
    if pts is None:
        return None
    pts = pts if white else 1 - pts
    board = game.board()
    rows = []  # per ply: (board before, move, mover is me, score from mover's view, depth, time)
    for node in game.mainline():
        s = cp_of(node.comment)
        rows.append((board.copy(), node.move, board.turn == mycol, s))
        board.push(node.move)
    worst, best_wp, times = None, 0.0, []
    seen = collections.Counter()  # our moves by phase and material type: base rates
    for i, (b, mv, mine, s) in enumerate(rows):
        if not mine:
            if s:
                best_wp = max(best_wp, wp(-s[0]))
            continue
        seen['phase:' + phase(b)] += 1
        seen['kind:' + kind(b)] += 1
        if s:
            times.append(s[2])
        before = next((r[3] for r in reversed(rows[:i]) if not r[2] and r[3]), None)  # opponent's score before our move
        after = next((r[3] for r in rows[i + 1:] if not r[2] and r[3]), None)  # opponent's score after it
        if not before or not after:
            continue
        drop = wp(-before[0]) - wp(-after[0])
        if worst is None or drop > worst["drop"]:
            worst = dict(drop=drop, ply=i, move_no=b.fullmove_number, phase=phase(b), kind=kind(b),
                         mat=material(b, mycol), own=s[0] if s else None, opp_before=-before[0], opp_after=-after[0],
                         t=s[2] if s else None, fen=b.fen(), san=b.san(mv), uci=mv.uci())
    return dict(seen=seen, fifty=board.halfmove_clock >= 100 and pts == 0.5, opp=opp, pts=pts, worst=worst, best_wp=best_wp, plies=len(rows), opening=game.headers.get("FEN", ""),
                mean_t=sum(times) / len(times) if times else 0, term=game.headers.get("Termination", ""))


def table(title, counter, total, base=None, prefix=""):
    print(f"\n{title}" + ("   (rate = errors per 1,000 of our moves played in that phase / type)" if base else ""))
    for k, v in counter.most_common():
        rate = f"   rate {1000 * v / base[prefix + k]:5.1f} ({base[prefix + k]} moves)" if base and base[prefix + k] else ""
        print(f"  {k:28s} {v:4d}  {100 * v / total:5.1f}%{rate}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgns", nargs="+")
    ap.add_argument("--engine", default="chesster")
    ap.add_argument("--fens", default="")
    ap.add_argument("--min-drop", type=float, default=0.20, help="win-probability drop that counts as a decisive error")
    a = ap.parse_args()
    games = []
    for p in a.pgns:
        with open(p, encoding="utf-8", errors="replace") as f:
            while (g := chess.pgn.read_game(f)) is not None:
                r = analyse(g, a.engine)
                if r and r["opp"].startswith("sf"):
                    games.append(r)
    n = len(games)
    if not n:
        print("no games found for", a.engine)
        return
    score = sum(g["pts"] for g in games)
    print(f"{n} games of {a.engine} against Stockfish levels: {score}/{n} ({100 * score / n:.1f}%)")
    by_opp = collections.defaultdict(list)
    for g in games:
        by_opp[g["opp"]].append(g["pts"])
    for o, v in sorted(by_opp.items()):
        print(f"  {o:8s} {100 * sum(v) / len(v):5.1f}% ({len(v)} games)")

    lost = [g for g in games if g["pts"] < 1 and g["worst"] and g["worst"]["drop"] >= a.min_drop]
    print(f"\nGames not won that contain a decisive error (win-probability drop >= {a.min_drop:.2f} on one move): {len(lost)}"
          f" of {sum(1 for g in games if g['pts'] < 1)} not won")
    if lost:
        base = sum((g["seen"] for g in games), collections.Counter())
        table("Phase of the decisive error", collections.Counter(g["worst"]["phase"] for g in lost), len(lost), base, "phase:")
        table("Material on the board", collections.Counter(g["worst"]["kind"] for g in lost), len(lost), base, "kind:")
        mv = collections.Counter(("moves 1-15" if g["worst"]["move_no"] <= 15 else "moves 16-30" if g["worst"]["move_no"] <= 30
                                  else "moves 31-50" if g["worst"]["move_no"] <= 50 else "move 51+") for g in lost)
        table("Move number", mv, len(lost))

        def view(w):
            if w["own"] is None:
                return "no own score"
            if wp(w["own"]) >= 0.5 and wp(w["opp_after"]) < 0.35:
                return "blind spot: we thought we were fine"
            if wp(w["opp_before"]) < 0.4:
                return "already worse before it"
            return "saw it (search too shallow?)"
        table("Did Chesster see it? (own eval at that move vs the opponent's after)", collections.Counter(view(g["worst"]) for g in lost), len(lost))
        fast = sum(1 for g in lost if g["worst"]["t"] is not None and g["worst"]["t"] < 0.6 * g["mean_t"])
        print(f"\nDecisive move played in under 60% of the game's average move time: {fast} of {len(lost)}"
              " (candidates for spending more time when the position is critical)")
        print("\nLargest single errors:")
        for g in sorted(lost, key=lambda g: -g["worst"]["drop"])[:8]:
            w = g["worst"]
            print(f"  {g['opp']:7s} move {w['move_no']:3d} {w['san']:7s} drop {w['drop']:.2f} own {w['own']} "
                  f"opp {w['opp_before']:+.0f} -> {w['opp_after']:+.0f}  {w['phase']}, {w['kind']}  {w['fen']}")
    conv = [g for g in games if g["best_wp"] >= 0.85 and g["pts"] < 1]
    print(f"\nWinning positions not converted (opponent's eval gave us >= 85% win probability at some point, game not won): "
          f"{len(conv)} ({sum(1 for g in conv if g['pts'] == 0)} of them lost, {sum(1 for g in conv if g['fifty'])} drawn by the 50-move rule)")
    table("Endings of all games not won", collections.Counter(g["term"] for g in games if g["pts"] < 1),
          max(1, sum(1 for g in games if g["pts"] < 1)))
    if a.fens and lost:
        with open(a.fens, "w", encoding="utf-8") as f:
            for g in lost:
                w = g["worst"]
                f.write(f"{w['fen']} pm {w['uci']}; c0 \"{g['opp']} drop {w['drop']:.2f} {w['phase']}\";\n")
        print(f"\nwrote {len(lost)} positions to {a.fens}")


if __name__ == "__main__":
    main()

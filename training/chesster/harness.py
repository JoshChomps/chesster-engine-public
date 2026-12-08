"""Evaluation harness: measures a net the way the search uses it, not by cp_mae.

    python -m chesster.harness build                      # once: puzzles + engine positions labelled by Stockfish
    python -m chesster.harness run --net mynet.chnet --depth 4 --name mynet
    python -m chesster.harness table                       # all results so far

Test sets (git-ignored, data/harness/):
  puzzles.jsonl    1000 Lichess puzzles, 200 per rating band (<1200, 1200-1600, 1600-2000, 2000-2400, 2400+), from the
                   Lichess/chess-puzzles dataset. The puzzle starts after the first stored move; the engine must find every
                   one of its moves (a different move that mates also counts, as on Lichess).
  positions.jsonl  1000 positions from Chesster's own games (out/*.pgn), so the positions are ones this engine reaches, labelled
                   by Stockfish ($STOCKFISH, depth LABEL_DEPTH, 1 thread): best move and score.
Metrics per (net, depth):
  puzzle_acc       share of puzzles solved, overall and per band. DeepMind (2024) found puzzle accuracy tracks playing strength.
  agree            engine's move == Stockfish's best move on positions.jsonl.
  wp_loss          mean win-probability lost by the engine's move, judged by Stockfish (0 = always best; in percentage points).
                   The closest offline proxy for game results. Stockfish evals of (position, move) are cached and shared by all nets.
  static_mse       net static eval vs Stockfish score, both as win probability (cp/400 logistic), on quiet positions.json rows.
Results append to data/harness/results.jsonl; `table` prints them. Games decide in the end (docs/TESTING.md); this is a
faster first filter.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import math
import os
import random
import subprocess
import sys
import time

import chess
import chess.engine
import chess.pgn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "data", "harness")
SF = os.environ.get("STOCKFISH", "stockfish")  # path to a Stockfish executable
RUST = os.path.join(os.path.dirname(ROOT), "target", "release", "chesster" + (".exe" if os.name == "nt" else ""))
BANDS = [(0, 1200), (1200, 1600), (1600, 2000), (2000, 2400), (2400, 4000)]
LABEL_DEPTH = 16


def wp(cp):
    """Win probability of a centipawn score on the trainer's scale (cp/400 logistic); mates are 0 or 1."""
    return 1.0 / (1.0 + math.exp(-max(-4000, min(4000, cp)) / 400.0))


def score_cp(score):
    """python-chess PovScore relative to the side to move -> cp, mates as +-10000."""
    return score.relative.score(mate_score=10000)


def path(name):
    return os.path.join(DIR, name)


def read_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")] if os.path.exists(p) else []


# ---------------------------------------------------------------- build
def build_puzzles(n_per_band=200, seed=0):
    out = path("puzzles.jsonl")
    if os.path.exists(out):
        print(f"{out} exists, keeping it")
        return
    from datasets import load_dataset

    ds = load_dataset("Lichess/chess-puzzles", split="train", streaming=True)
    rng = random.Random(seed)
    got = {b: [] for b in BANDS}
    seen = 0
    for r in ds:
        seen += 1
        if rng.random() > 0.2:  # thin the stream so puzzles are not all from one stretch of ids
            continue
        rating = int(r["Rating"])
        band = next(b for b in BANDS if b[0] <= rating < b[1])
        if len(got[band]) < n_per_band and int(r.get("RatingDeviation", 100)) <= 100:
            got[band].append(dict(id=r["PuzzleId"], fen=r["FEN"], moves=r["Moves"].split(), rating=rating, themes=r["Themes"]))
        if all(len(v) >= n_per_band for v in got.values()):
            break
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for b in BANDS:
            for p in got[b]:
                f.write(json.dumps(p) + "\n")
    os.replace(out + ".tmp", out)
    print(f"puzzles: {sum(len(v) for v in got.values())} written after reading {seen} rows -> {out}")


def build_positions(n=1000, seed=0, jobs=6):
    out = path("positions.jsonl")
    if os.path.exists(out):
        print(f"{out} exists, keeping it")
        return
    rng = random.Random(seed)
    cand, seen = [], set()
    pgns = sorted(glob.glob(os.path.join(ROOT, "out", "*.pgn")))
    for p in pgns:
        with open(p, encoding="utf-8") as f:
            while (g := chess.pgn.read_game(f)) is not None:
                b = g.board()
                fens = []
                for mv in g.mainline_moves():
                    b.push(mv)
                    if b.ply() >= 12 and not b.is_game_over(claim_draw=True):
                        fens.append(b.fen())
                for fen in rng.sample(fens, min(3, len(fens))):
                    key = " ".join(fen.split()[:4])
                    if key not in seen:
                        seen.add(key)
                        cand.append(fen)
    rng.shuffle(cand)
    cand = cand[:n]
    print(f"positions: {len(cand)} sampled from {len(pgns)} PGN files; labelling with Stockfish depth {LABEL_DEPTH} on {jobs} processes")

    def label(chunk):
        eng = chess.engine.SimpleEngine.popen_uci(SF)
        eng.configure({"Threads": 1, "Hash": 64})
        rows = []
        for fen in chunk:
            info = eng.analyse(chess.Board(fen), chess.engine.Limit(depth=LABEL_DEPTH))
            rows.append(dict(fen=fen, best=info["pv"][0].uci(), cp=score_cp(info["score"])))
        eng.quit()
        return rows

    chunks = [cand[i::jobs] for i in range(jobs)]
    with cf.ThreadPoolExecutor(jobs) as ex:
        rows = [r for part in ex.map(label, chunks) for r in part]
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(out + ".tmp", out)
    print(f"positions: {len(rows)} labelled -> {out}")


# ---------------------------------------------------------------- run
class SfCache:
    """Stockfish score of the position after (fen, move), from the mover's view; persisted so every net reuses it."""

    def __init__(self):
        self.p = path("sf_after.json")
        self.d = json.load(open(self.p)) if os.path.exists(self.p) else {}

    def fill(self, pairs, jobs):
        todo = sorted({(f, m) for f, m in pairs if f"{f}|{m}" not in self.d})
        if not todo:
            return

        def work(chunk):
            eng = chess.engine.SimpleEngine.popen_uci(SF)
            eng.configure({"Threads": 1, "Hash": 64})
            res = {}
            for fen, mv in chunk:
                b = chess.Board(fen)
                b.push_uci(mv)
                if b.is_checkmate():
                    res[f"{fen}|{mv}"] = 10000
                elif b.is_game_over(claim_draw=True):
                    res[f"{fen}|{mv}"] = 0
                else:
                    res[f"{fen}|{mv}"] = -score_cp(eng.analyse(b, chess.engine.Limit(depth=LABEL_DEPTH - 1))["score"])
            eng.quit()
            return res

        with cf.ThreadPoolExecutor(jobs) as ex:
            for r in ex.map(work, [todo[i::jobs] for i in range(jobs)]):
                self.d.update(r)
        json.dump(self.d, open(self.p + ".tmp", "w"))
        os.replace(self.p + ".tmp", self.p)


def engine_cmd(args):
    if args.engine:
        return args.engine.split()
    return [RUST, "--net", os.path.abspath(args.net)] + (["--off", args.off] if args.off else [])


def search_all(cmd, limit, jobs, puzzles, positions):
    """Runs the engine with `limit` (fixed depth or fixed time) on every puzzle move and every position, `jobs` processes in parallel."""

    def work(part):
        eng = chess.engine.SimpleEngine.popen_uci(cmd, timeout=120)
        out_p, out_m = [], []
        for kind, item in part:
            if kind == "pos":
                b = chess.Board(item["fen"])
                out_m.append((item["fen"], eng.play(b, limit, game=object()).move.uci()))
                continue
            b = chess.Board(item["fen"])
            moves = item["moves"]
            b.push_uci(moves[0])
            ok, game = True, object()
            for i in range(1, len(moves), 2):
                mv = eng.play(b, limit, game=game).move
                if mv.uci() != moves[i]:
                    b2 = b.copy()
                    b2.push(mv)
                    ok = b2.is_checkmate()
                    break
                b.push_uci(moves[i])
                if i + 1 < len(moves):
                    b.push_uci(moves[i + 1])
            out_p.append((item["id"], item["rating"], ok))
        eng.quit()
        return out_p, out_m

    items = [("puz", p) for p in puzzles] + [("pos", p) for p in positions]
    random.Random(1).shuffle(items)  # spread slow and fast items over the workers
    with cf.ThreadPoolExecutor(jobs) as ex:
        parts = list(ex.map(work, [items[i::jobs] for i in range(jobs)]))
    return [x for a, _ in parts for x in a], dict(x for _, b in parts for x in b)


def static_mse(net, positions):
    """Rust `eval` (static net output as a logit) vs Stockfish's score, as win probability, on quiet positions."""
    quiet = []
    for r in positions:
        b = chess.Board(r["fen"])
        if not b.is_check() and not b.is_capture(chess.Move.from_uci(r["best"])) and abs(r["cp"]) < 5000:
            quiet.append(r)
    out = subprocess.run([RUST, "eval", os.path.abspath(net)], input="\n".join(r["fen"] for r in quiet),
                         capture_output=True, text=True, check=True).stdout.split()
    errs = [(1 / (1 + math.exp(-float(v))) - wp(r["cp"])) ** 2 for v, r in zip(out, quiet)]
    return sum(errs) / len(errs), len(quiet)


def run(args):
    puzzles, positions = read_jsonl(path("puzzles.jsonl")), read_jsonl(path("positions.jsonl"))
    if not puzzles or not positions:
        sys.exit("test sets missing: run `python -m chesster.harness build` first")
    if args.limit:
        puzzles, positions = puzzles[::max(1, len(puzzles) // args.limit)], positions[: args.limit]
    t0 = time.time()
    limit = chess.engine.Limit(time=args.movetime) if args.movetime else chess.engine.Limit(depth=args.depth)
    solved, moves = search_all(engine_cmd(args), limit, args.jobs, puzzles, positions)
    t_search = time.time() - t0
    cache = SfCache()
    cache.fill([(r["fen"], moves[r["fen"]]) for r in positions if moves[r["fen"]] != r["best"]], args.jobs)
    loss, agree = [], 0
    for r in positions:
        mv = moves[r["fen"]]
        if mv == r["best"]:
            agree += 1
            loss.append(0.0)
        else:
            loss.append(max(0.0, wp(r["cp"]) - wp(cache.d[f"{r['fen']}|{mv}"])))
    res = dict(name=args.name or os.path.basename(args.net or args.engine), net=args.net, engine=args.engine, off=args.off,
               depth=None if args.movetime else args.depth, movetime=args.movetime or None, n_puzzles=len(puzzles), n_positions=len(positions),
               puzzle_acc=round(sum(ok for *_, ok in solved) / len(solved), 4),
               agree=round(agree / len(positions), 4), wp_loss=round(100 * sum(loss) / len(loss), 3),
               search_sec=round(t_search, 1), time=time.strftime("%Y-%m-%d %H:%M"))
    for lo, hi in BANDS:
        s = [ok for _, rt, ok in solved if lo <= rt < hi]
        if s:
            res[f"puz_{lo}"] = round(sum(s) / len(s), 3)
    if args.net:
        res["static_mse"], res["n_quiet"] = static_mse(args.net, positions)
        res["static_mse"] = round(res["static_mse"], 5)
    with open(path("results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res))


def table(_args):
    rows = read_jsonl(path("results.jsonl"))
    cols = ["name", "depth", "movetime", "puzzle_acc", "agree", "wp_loss", "static_mse"] + [f"puz_{lo}" for lo, _ in BANDS]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r.get(c, "")) for c in cols))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--jobs", type=int, default=6)
    r = sub.add_parser("run")
    r.add_argument("--net", help=".chnet for the Rust engine (also enables static_mse)")
    r.add_argument("--engine", help="any UCI command instead of the Rust engine")
    r.add_argument("--off", default="", help="Rust search features to disable (ablation)")
    r.add_argument("--depth", type=int, default=4)
    r.add_argument("--movetime", type=float, default=0,
                   help="seconds per move instead of fixed depth: charges slow nets for their speed (use to compare net sizes)")
    r.add_argument("--jobs", type=int, default=6, help="engine processes in parallel")
    r.add_argument("--limit", type=int, default=0, help="use only about this many puzzles and positions (quick check)")
    r.add_argument("--name", default="")
    sub.add_parser("table")
    a = ap.parse_args()
    os.makedirs(DIR, exist_ok=True)
    if a.cmd == "build":
        build_puzzles()
        build_positions(jobs=a.jobs)
    elif a.cmd == "run":
        if not (a.net or a.engine):
            ap.error("give --net or --engine")
        run(a)
    else:
        table(a)


if __name__ == "__main__":
    main()

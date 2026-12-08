"""Positions from game records (PGN): adds the 50-move counter, repetition count, game result and the move played.

    python -m chesster.games_data --pgn games.pgn.zst --out data/games_x.pt [--require-eval] [--procs 3]

Sources: Lichess monthly game files (.pgn.zst; a share of games carries `[%eval ...]` comments, White's view, of the position
after the move), PGN Mentor (.zip of PGN), TCEC (.pgn), or plain .pgn. One reader splits the text into games; worker processes
parse them with python-chess (correct before fast). Output: a dict of tensors in the existing layout plus new columns, with
train / validation split **by game** (crc32 of the movetext), so no game sits on both sides.

Per position (side-to-move view, like the rest of the pipeline):
  idx (32 x int16), x (castling / en-passant byte, as data.fast_extra), hm (halfmove clock, capped at 100), rep (earlier
  occurrences of this position in the game: 0, 1, 2), ply, res (game result for the side to move: 1, 0.5, 0), y (win probability
  from the eval label, NaN when the game has no eval there), pol_played (the move played, 4096 indexing; NOT the engine's best
  move, so it is kept apart from `pol`).
Filters (flags, defaults stated in main): skip the first plies, drop short games, abnormal results and bullet, keep one position
every `every` plies (but every position whose halfmove clock is >= 20 or that repeats: those are scarce), quiet only (not in check, move played not a capture), dedupe by (position, hm bucket, rep) within the build.
The build writes a shard every `--shard-games` kept games and a progress file, so an interrupted build resumes where it stopped.
"""
import argparse
import io
import json
import multiprocessing as mp
import os
import zipfile
import zlib

import chess
import chess.pgn
import numpy as np
import torch

from .data import MATE_CP, cp_to_prob, fast_extra, fast_row

COLS = ("idx", "x", "hm", "rep", "ply", "res", "y", "pol_played")
RESULT = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def open_text(path):
    """Text stream of one PGN source: .pgn, .zip (all .pgn members) or .pgn.zst (streamed, never unpacked to disk)."""
    if path.endswith(".zst"):
        import zstandard  # pip install zstandard

        raw = open(path, "rb")
        return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8", errors="replace")
    if path.endswith(".zip"):
        z = zipfile.ZipFile(path)
        text = "\n\n".join(z.read(n).decode("utf-8", "replace") for n in z.namelist() if n.lower().endswith(".pgn"))
        return io.StringIO(text)
    return open(path, encoding="utf-8", errors="replace")


def split_games(stream):
    """Yields the raw text of each game (headers + movetext). A game starts at an `[Event ` line after movetext."""
    buf, in_moves = [], False
    for line in stream:
        if line.startswith("[") and in_moves:
            yield "".join(buf)
            buf, in_moves = [], False
        if line.strip() and not line.startswith("["):
            in_moves = True
        buf.append(line)
    if buf and in_moves:
        yield "".join(buf)


def is_bullet(tc):
    """Lichess rule: estimated duration base + 40 x increment under 180 s is bullet. Unknown control: not bullet."""
    try:
        base, inc = tc.split("+")
        return int(base) + 40 * int(inc) < 180
    except (ValueError, AttributeError):
        return False


def parse_eval(comment):
    """`[%eval 0.35]` -> centipawns (White's view); `[%eval #-3]` -> ('mate', -3); none -> None."""
    i = comment.find("[%eval ")
    if i < 0:
        return None
    v = comment[i + 7:comment.index("]", i)].strip()
    if v.startswith("#"):
        return ("mate", int(v[1:]))
    return round(float(v) * 100)


def game_rows(text, opt):
    """Rows of one game as a list of tuples in COLS order, and whether the game goes to validation. [] if filtered out."""
    if opt["require_eval"] and "[%eval" not in text:
        return [], False
    g = chess.pgn.read_game(io.StringIO(text))
    if g is None or g.errors:
        return [], False
    h = g.headers
    res = RESULT.get(h.get("Result"))
    if res is None or (opt["no_bullet"] and is_bullet(h.get("TimeControl"))):
        return [], False
    if h.get("Variant", "Standard") not in ("Standard", "From Position") or "FEN" in h:
        return [], False  # no Chess960 / set-up positions: castling and counters would not match a normal game
    if opt["min_elo"]:
        try:
            if min(int(h.get("WhiteElo", 0)), int(h.get("BlackElo", 0))) < opt["min_elo"]:
                return [], False
        except ValueError:
            return [], False
    nodes = list(g.mainline())
    if len(nodes) < opt["min_plies"]:
        return [], False
    gh = zlib.crc32(" ".join(n.move.uci() for n in nodes).encode())
    is_val = gh % 10 == 0
    offset = gh % opt["every"]
    board = g.board()
    seen = {}
    prev_eval = None  # eval of the current position (attached to the move that led here)
    rows = []
    for n in nodes:
        key = board._transposition_key()
        rep = seen.get(key, 0)
        seen[key] = rep + 1
        mv = n.move
        ply = board.ply()
        rare = opt.get("rare_all", True) and (board.halfmove_clock >= 20 or rep > 0)  # kept every ply: they are scarce
        if ply >= opt["skip_plies"] and ((ply - offset) % opt["every"] == 0 or rare):
            quiet = not board.is_check() and not board.is_capture(mv)
            ok_label = prev_eval is not None and (opt["keep_mates"] or not isinstance(prev_eval, tuple))
            if (quiet or not opt["quiet"]) and (ok_label or not opt["require_eval"]):
                fen = board.fen()
                idx, pol, _ = fast_row(fen, mv.uci())
                stm_white = board.turn == chess.WHITE
                y = float("nan")
                if ok_label:
                    cp = (MATE_CP if prev_eval[1] > 0 else -MATE_CP) if isinstance(prev_eval, tuple) else max(-1500, min(1500, prev_eval))
                    y = float(cp_to_prob(cp if stm_white else -cp))
                rows.append((idx, fast_extra(fen), min(board.halfmove_clock, 100), min(rep, 2), ply,
                             res if stm_white else 1.0 - res, y, pol))
        prev_eval = parse_eval(n.comment)
        board.push(mv)
    return rows, is_val


def _work(batch_opt):
    batch, opt = batch_opt
    out = []
    for text in batch:
        try:
            out.append(game_rows(text, opt))
        except (ValueError, KeyError, IndexError, AssertionError):
            out.append(([], False))
    return out


def _to_tensors(rows, prefix):
    if not rows:
        return {}
    c = list(zip(*rows))
    return {
        prefix + "idx": torch.from_numpy(np.stack(c[0])),
        prefix + "x": torch.tensor(c[1], dtype=torch.uint8),
        prefix + "hm": torch.tensor(c[2], dtype=torch.uint8),
        prefix + "rep": torch.tensor(c[3], dtype=torch.uint8),
        prefix + "ply": torch.tensor(c[4], dtype=torch.int16),
        prefix + "res": torch.tensor(c[5], dtype=torch.float32),
        prefix + "y": torch.tensor(c[6], dtype=torch.float32),
        prefix + "pol_played": torch.tensor(c[7], dtype=torch.int16),  # 0..4095; adapt widens it for the trainer
    }


def adapt(d):
    """Turn a game-based dataset into the trainer's layout, in place: rows without an eval label are dropped (result-only
    targets are not used yet), the move played becomes the policy target `pol` (a weaker label than Stockfish's best move; the
    policy weight is small), hm and rep become the counter byte `c` (model.counter_byte), `res` is kept for result blending.
    No legal-move masks: policy accuracy is not reported for these sets."""
    from .model import POLICY, counter_byte

    for p in ("tr_", "va_"):
        keep = ~torch.isnan(d[p + "y"])
        for c in COLS + ("c",):
            if p + c in d:
                d[p + c] = d[p + c][keep]
        d[p + "pol"] = d.pop(p + "pol_played").long()
        d[p + "c"] = counter_byte(d.pop(p + "hm"), d.pop(p + "rep"))
        d.pop(p + "ply", None)
    d["va_legal"] = torch.zeros(0, POLICY, dtype=torch.bool)
    return d


def dedupe_key(row):
    idx, x, hm, rep = row[0], row[1], row[2], row[3]
    return zlib.crc32(idx.tobytes() + bytes([x, min(hm // 10, 9), rep]))


class Seen:
    """Fixed-size bit table of dedupe keys (2^31 bits = 256 MB): a Python set of 40M+ keys would take several GB.
    Two keys sharing the top 31 bits of their crc32 count as one: at 40M rows under 1% of rows are dropped wrongly."""

    def __init__(self):
        self.bits = np.zeros(1 << 28, np.uint8)

    def add(self, k):
        """True if k was new (and marks it)."""
        k >>= 1
        i, m = k >> 3, 1 << (k & 7)
        if self.bits[i] & m:
            return False
        self.bits[i] |= m
        return True


def build(pgns, out, opt, procs=3, shard_games=50_000, batch=500, max_games=None, max_rows=None):
    """Streams the PGN files, writes shards under `out + '.shards'`, merges them into `out`. Resumable.
    max_rows: stop once train + validation rows reach this (the merge holds the whole set in RAM)."""
    sdir = out + ".shards"
    os.makedirs(sdir, exist_ok=True)
    prog_path = os.path.join(sdir, "progress.json")
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"games_read": 0, "shards": [], "stats": {}}
    stats = prog["stats"] or {"games_read": 0, "games_kept": 0, "train": 0, "val": 0, "dupes": 0}
    seen = Seen()
    for s in prog["shards"]:  # rebuild the dedupe table from finished shards
        d = torch.load(os.path.join(sdir, s))
        for p in ("tr_", "va_"):
            if p + "idx" in d:
                for i in range(len(d[p + "idx"])):
                    seen.add(dedupe_key((d[p + "idx"][i].numpy(), int(d[p + "x"][i]), int(d[p + "hm"][i]), int(d[p + "rep"][i]))))
        del d

    def games():
        for p in pgns:
            with open_text(p) as f:
                yield from split_games(f)

    def batches():
        cur, skip, n = [], prog["games_read"], 0
        for t in games():
            n += 1
            if n <= skip:
                continue
            if max_games and n > max_games:
                break
            cur.append(t)
            if len(cur) == batch:
                yield cur
                cur = []
        if cur:
            yield cur

    tr, va, kept_since = [], [], 0

    def flush():
        nonlocal tr, va, kept_since
        name = f"shard_{len(prog['shards']):04d}.pt"
        d = {**_to_tensors(tr, "tr_"), **_to_tensors(va, "va_")}
        torch.save(d, os.path.join(sdir, name + ".tmp"))
        os.replace(os.path.join(sdir, name + ".tmp"), os.path.join(sdir, name))
        prog["shards"].append(name)
        prog["games_read"] = stats["games_read"]
        prog["stats"] = stats
        json.dump(prog, open(prog_path + ".tmp", "w"))
        os.replace(prog_path + ".tmp", prog_path)
        print(f"  shard {name}: {stats}", flush=True)
        tr, va, kept_since = [], [], 0

    stats["games_read"] = prog["games_read"]
    pool = mp.get_context("spawn").Pool(procs) if procs > 1 else None
    it = (pool.imap(_work, ((b, opt) for b in batches()), chunksize=1) if pool else (_work((b, opt)) for b in batches()))
    try:
        for results in it:
            for rows, is_val in results:
                stats["games_read"] += 1
                if not rows:
                    continue
                stats["games_kept"] += 1
                kept_since += 1
                for r in rows:
                    if not seen.add(dedupe_key(r)):
                        stats["dupes"] += 1
                        continue
                    (va if is_val else tr).append(r)
                    stats["val" if is_val else "train"] += 1
            if kept_since >= shard_games:
                flush()
            if max_rows and stats["train"] + stats["val"] >= max_rows:
                print(f"reached {max_rows} rows, stopping", flush=True)
                break
        if tr or va or not prog["shards"]:
            flush()
    finally:
        if pool:
            pool.terminate()  # after --max-rows the workers may still hold unread batches; nothing in them is needed
    merged = {}
    for k in [p + c for p in ("tr_", "va_") for c in COLS]:  # one column at a time, shards memory-mapped: keeps peak RAM low
        got = []
        for s in prog["shards"]:
            d = torch.load(os.path.join(sdir, s), mmap=True)
            if k in d:
                got.append(d[k])
        if got:
            merged[k] = torch.cat(got)
        del got
    merged["meta"] = dict(sources=[os.path.basename(p) for p in pgns], opt=opt, stats=stats)
    torch.save(merged, out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"wrote {out}: {stats}", flush=True)
    return merged


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pgn", nargs="+", required=True, help=".pgn, .zip or .pgn.zst files, read in order")
    p.add_argument("--out", required=True)
    p.add_argument("--procs", type=int, default=3)
    p.add_argument("--require-eval", action="store_true", help="keep only positions with an [%%eval] label (Lichess)")
    p.add_argument("--keep-mates", action="store_true", help="label mate evals +-MATE_CP (default: drop them)")
    p.add_argument("--all", dest="quiet", action="store_false", help="keep non-quiet positions too (default: quiet only)")
    p.add_argument("--skip-plies", type=int, default=8)
    p.add_argument("--min-plies", type=int, default=20)
    p.add_argument("--every", type=int, default=3, help="keep one position every N plies")
    p.add_argument("--min-elo", type=int, default=0, help="both players at least this rating (0 = no limit)")
    p.add_argument("--allow-bullet", dest="no_bullet", action="store_false")
    p.add_argument("--no-rare-all", dest="rare_all", action="store_false",
                   help="apply --every to all positions (default: keep every position with halfmove clock >= 20 or a repetition)")
    p.add_argument("--max-games", type=int, default=None, help="stop after reading this many games (sampling)")
    p.add_argument("--max-rows", type=int, default=None, help="stop once train + validation rows reach this")
    p.add_argument("--shard-games", type=int, default=50_000)
    a = p.parse_args()
    try:
        os.nice(10)
    except (AttributeError, OSError):
        try:
            import psutil

            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    opt = dict(require_eval=a.require_eval, keep_mates=a.keep_mates, quiet=a.quiet, skip_plies=a.skip_plies,
               min_plies=a.min_plies, every=a.every, min_elo=a.min_elo, no_bullet=a.no_bullet, rare_all=a.rare_all)
    build(a.pgn, a.out, opt, procs=a.procs, shard_games=a.shard_games, max_games=a.max_games, max_rows=a.max_rows)


if __name__ == "__main__":
    main()

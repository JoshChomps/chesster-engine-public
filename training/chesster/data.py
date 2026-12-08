"""Datasets: sparse piece indices, win-probability target (side-to-move view) and best-move target.

source='lichess': Stockfish-evaluated positions streamed from the Lichess eval dataset. The first move of the stored
  principal variation is the policy label. Rows are parsed straight from the FEN string (no python-chess on the hot
  path), split train/val by a hash of the FEN so no position sits on both sides, and built by several worker processes,
  each on its own slice of the dataset. Each worker's result is saved as a shard file, so an interrupted build resumes
  with only the unfinished shards redone. Network errors are retried. Mate-scored rows are skipped unless keep_mates
  (then labelled +-MATE_CP, beyond the 1500 cp clip); quiet=True keeps only quiet rows (see quiet_mask).
source='synthetic': random-game positions, labelled by material and a greedy capture move (pipeline smoke test only).

A dataset is a dict of tensors; `cache` saves the merged result with torch.save so a rerun skips the build.
"""
import multiprocessing as mp
import os
import random
import time
import zlib

import chess
import numpy as np
import torch

from .model import MAXP, PAD, extra_bits, legal_mask, move_index, piece_indices

DATASET = "Lichess/chess-position-evaluations"
PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
MATE_CP = 2000  # label for a forced mate when keep_mates (win probability 0.993 at the cp/400 scale)
MAX_LEGAL_EVAL = 20000  # validation positions that carry a legal-move mask (4 KB each)
_PT = {c: i for i, c in enumerate("pnbrqk")}
_VAL = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9}


def material(board):  # white minus black, in pawns
    return sum(v * (len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK))) for p, v in PIECE_VALUE.items())


def cp_to_prob(cp):
    return 1.0 / (1.0 + np.exp(-cp / 400.0))


def fast_row(fen, uci):
    """(piece indices, policy index, white-minus-black material) from a FEN and a UCI move; matches model.piece_indices."""
    parts = fen.split(" ")
    black = parts[1] == "b"
    idx = np.full(MAXP, PAD, dtype=np.int16)
    n, mat, rank = 0, 0, 7
    for row in parts[0].split("/"):
        file = 0
        for ch in row:
            if ch.isdigit():
                file += int(ch)
                continue
            sq = rank * 8 + file
            own = ch.isupper() != black
            lo = ch.lower()
            if lo != "k":
                mat += _VAL[lo] if ch.isupper() else -_VAL[lo]
            idx[n] = ((0 if own else 6) + _PT[lo]) * 64 + (sq ^ 56 if black else sq)
            n += 1
            file += 1
        rank -= 1
    f = ord(uci[0]) - 97 + 8 * (int(uci[1]) - 1)
    t = ord(uci[2]) - 97 + 8 * (int(uci[3]) - 1)
    if not (0 <= f < 64 and 0 <= t < 64):
        raise ValueError(uci)
    if black:
        f, t = f ^ 56, t ^ 56
    return idx, f * 64 + t, mat


def fast_extra(fen):
    """Castling and en-passant state as one byte, side-to-move view (matches model.extra_bits).
    bits 0-3: own king-side, own queen-side, opponent king-side, opponent queen-side castling right.
    bits 4-7: en-passant file + 1 (0 = none), set only when a pawn of the side to move stands next to the pushed pawn,
    so the feature does not depend on whether the FEN source writes the square after every double push."""
    parts = fen.split(" ")
    black = parts[1] == "b"
    c = parts[2] if len(parts) > 2 else "-"
    own, opp = ("kq", "KQ") if black else ("KQ", "kq")
    x = (own[0] in c) | (own[1] in c) << 1 | (opp[0] in c) << 2 | (opp[1] in c) << 3
    ep = parts[3] if len(parts) > 3 else "-"
    if ep != "-":
        f = ord(ep[0]) - 97
        row = parts[0].split("/")[4 if black else 3]  # FEN rows run from rank 8 down: rank 4 for Black to move, rank 5 for White
        cells = []
        for ch in row:
            cells.extend("." * int(ch) if ch.isdigit() else ch)
        pawn = "p" if black else "P"
        if (f > 0 and cells[f - 1] == pawn) or (f < 7 and cells[f + 1] == pawn):
            x |= (f + 1) << 4
    return x


def _stack(idx, y, pol):
    return torch.from_numpy(np.stack(idx)), torch.tensor(y, dtype=torch.float32), torch.tensor(pol, dtype=torch.int64)


def _pack(tr, va, legal):
    d = {}
    d["tr_idx"], d["tr_y"], d["tr_pol"] = _stack(*[c for c in zip(*tr)][:3])
    d["va_idx"], d["va_y"], d["va_pol"] = _stack(*[c for c in zip(*va)][:3])
    d["tr_x"] = torch.tensor([r[3] for r in tr], dtype=torch.uint8)
    d["va_x"] = torch.tensor([r[3] for r in va], dtype=torch.uint8)
    d["va_legal"] = torch.from_numpy(np.stack(legal))
    return d


def synthetic(n_train, n_val, seed=0):
    rng = random.Random(seed)
    tr, va, legal = [], [], []
    while len(tr) < n_train or len(va) < n_val:
        b = chess.Board()
        for _ in range(rng.randint(8, 80)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if b.is_game_over():
            continue
        black = b.turn == chess.BLACK
        best = max(b.legal_moves, key=lambda m: (b.is_capture(m), rng.random()))
        stm_mat = material(b) * (-1 if black else 1)
        row = (piece_indices(b), cp_to_prob(stm_mat * 100), move_index(best, black), extra_bits(b))
        if rng.random() < 0.1 and len(va) < n_val:
            va.append(row)
            if len(legal) < MAX_LEGAL_EVAL:
                legal.append(legal_mask(b))
        elif len(tr) < n_train:
            tr.append(row)
    return _pack(tr, va, legal)


def _worker(a):
    """Builds one shard: its slice of the stream until the train/val quotas fill. Returns (shard path, sign agree, checked)."""
    w, W, n_tr, n_va, min_depth, path, keep_mates, quiet = a
    if os.path.exists(path):
        return path, None
    from datasets import load_dataset

    tri, trv, trp = np.empty((n_tr, MAXP), np.int16), np.empty(n_tr, np.float32), np.empty(n_tr, np.int16)
    vai, vav, vap = np.empty((n_va, MAXP), np.int16), np.empty(n_va, np.float32), np.empty(n_va, np.int16)
    trx, vax = np.empty(n_tr, np.uint8), np.empty(n_va, np.uint8)
    ntr = nva = 0
    va_fens, seen = [], set()
    agree = checked = consumed = retries = 0

    def stream():
        ds = load_dataset(DATASET, split="train", streaming=True)
        if W > 1:
            ds = ds.shard(num_shards=W, index=w)
        return ds.skip(consumed) if consumed else ds

    done = False
    while not done:
        try:
            for r in stream():
                consumed += 1
                if ntr >= n_tr and nva >= n_va:
                    done = True
                    break
                if not r["line"] or r["depth"] is None or int(r["depth"]) < min_depth:
                    continue
                if r["cp"] is None and not (keep_mates and r["mate"] is not None):
                    continue
                fen = r["fen"]
                h = zlib.crc32(fen.encode())
                if h in seen:
                    continue
                is_val = h % 10 == 0
                if (nva >= n_va) if is_val else (ntr >= n_tr):
                    continue
                try:
                    idx, pol, mat = fast_row(fen, r["line"].split()[0])
                    ext = fast_extra(fen)
                except (ValueError, KeyError, IndexError):
                    continue
                if quiet and not _quiet_chunk((idx[None], np.array([pol])))[0]:
                    continue
                seen.add(h)
                cp = max(-1500, min(1500, r["cp"])) if r["cp"] is not None else (MATE_CP if r["mate"] > 0 else -MATE_CP)
                black = fen.split(" ")[1] == "b"
                if checked < 2000 and abs(mat) >= 3 and r["cp"] is not None:
                    checked += 1
                    agree += (mat > 0) == (cp > 0)
                y = cp_to_prob(-cp if black else cp)
                if is_val:
                    vai[nva], vav[nva], vap[nva], vax[nva] = idx, y, pol, ext
                    nva += 1
                    va_fens.append(fen + " 0 1")
                else:
                    tri[ntr], trv[ntr], trp[ntr], trx[ntr] = idx, y, pol, ext
                    ntr += 1
                if (ntr + nva) % 100000 == 0:
                    print(f"  shard {w + 1}/{W}: {ntr} train / {nva} val", flush=True)
            else:
                done = True  # stream exhausted before the quota filled
                print(f"  shard {w + 1}/{W}: stream ended early at {ntr} train / {nva} val", flush=True)
        except Exception as e:  # network hiccups, HF rate limits
            retries += 1
            if retries > 8:
                raise
            print(f"  shard {w + 1}/{W}: {type(e).__name__}: {str(e)[:100]}; retry {retries} after {consumed} rows", flush=True)
            time.sleep(min(60, 5 * retries))
    if not ntr or not nva:
        raise RuntimeError(f"shard {w} produced no data (train={ntr}, val={nva})")
    tmp = path + ".tmp"
    torch.save(dict(tr_idx=torch.from_numpy(tri[:ntr]), tr_y=torch.from_numpy(trv[:ntr]), tr_pol=torch.from_numpy(trp[:ntr]).long(),
                    va_idx=torch.from_numpy(vai[:nva]), va_y=torch.from_numpy(vav[:nva]), va_pol=torch.from_numpy(vap[:nva]).long(),
                    tr_x=torch.from_numpy(trx[:ntr]), va_x=torch.from_numpy(vax[:nva]), va_fens=va_fens), tmp)
    os.replace(tmp, path)
    return path, (agree, checked)


def lichess(n_train, n_val, workers=None, shard_dir="shards", min_depth=20, procs=None, keep_mates=False, quiet=False):
    from datasets import load_dataset

    workers = workers or os.cpu_count() or 1
    try:
        n_shards = load_dataset(DATASET, split="train", streaming=True).n_shards
    except Exception:
        n_shards = 1
    W = max(1, min(workers, n_shards))
    os.makedirs(shard_dir, exist_ok=True)
    tag = ("_mates" if keep_mates else "") + ("_quiet" if quiet else "") + "_x"  # _x: shards carry the castling/en-passant byte
    jobs = [(w, W, -(-n_train // W), -(-n_val // W), min_depth,
             os.path.join(shard_dir, f"shard_{w}of{W}_{n_train}_{n_val}{tag}.pt"), keep_mates, quiet) for w in range(W)]
    print(f"building dataset: {W} jobs on {min(procs or W, W)} process(es) (source has {n_shards} file shards)", flush=True)
    if W == 1:
        results = [_worker(jobs[0])]
    else:
        with mp.get_context("spawn").Pool(min(procs or W, W)) as pool:
            results = pool.map(_worker, jobs, chunksize=1)
    agree = sum(r[1][0] for r in results if r[1])
    checked = sum(r[1][1] for r in results if r[1])
    if checked and agree / checked < 0.5:
        raise RuntimeError(f"cp sign agrees with material only {agree}/{checked}: perspective assumption wrong, fix data._worker")
    d, fens = {}, []
    for k in ("tr_idx", "tr_y", "tr_pol", "tr_x", "va_idx", "va_y", "va_pol", "va_x"):  # one key at a time to keep peak memory low
        d[k] = torch.cat([torch.load(r[0])[k] for r in results])
    for r in results:
        fens += torch.load(r[0])["va_fens"]
    g = torch.Generator().manual_seed(0)  # mix shards so the legal-mask subset is not from one shard
    perm = torch.randperm(len(d["va_idx"]), generator=g)
    for k in ("va_idx", "va_y", "va_pol", "va_x"):
        d[k] = d[k][perm]
    fens = [fens[i] for i in perm.tolist()]
    d["va_legal"] = torch.from_numpy(np.stack([legal_mask(chess.Board(f)) for f in fens[:MAX_LEGAL_EVAL]]))
    return d


def load(source, n_train, n_val, cache=None, workers=None, procs=None, keep_mates=False, quiet=False):
    if cache and os.path.exists(cache):
        print(f"loading cached dataset {cache}", flush=True)
        return torch.load(cache)
    if source == "synthetic":
        d = synthetic(n_train, n_val)
    else:
        d = lichess(n_train, n_val, workers, shard_dir=(cache + ".shards") if cache else "shards", procs=procs,
                    keep_mates=keep_mates, quiet=quiet)
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        tmp = cache + ".tmp"
        torch.save(d, tmp)
        os.replace(tmp, cache)
    return d


def _quiet_chunk(a):
    idx, pol = a
    out = np.zeros(len(idx), dtype=bool)
    for i in range(len(idx)):
        pm = {}
        for f in idx[i]:
            if f >= PAD:
                break
            plane, sq = divmod(int(f), 64)
            pm[sq] = chess.Piece(plane % 6 + 1, chess.WHITE if plane < 6 else chess.BLACK)
        b = chess.Board(None)
        b.set_piece_map(pm)
        frm, to = divmod(int(pol[i]), 64)
        mover = pm.get(frm)
        capture = to in pm or (mover is not None and mover.piece_type == chess.PAWN and frm % 8 != to % 8)
        out[i] = not capture and not b.is_check()
    return out


def quiet_mask(idx, pol, cache=None, procs=8):
    """True where the side to move is not in check and the labelled best move is not a capture (Stockfish's "smart fen
    skipping"): the search only asks the net about quiet positions, since quiescence resolves captures first.
    Rows are in side-to-move view (own pieces = white). Cached next to the dataset because it takes a few minutes."""
    if cache and os.path.exists(cache):
        return torch.load(cache)
    idx_np, pol_np = idx.numpy(), pol.numpy()
    step = 100_000
    parts = [(idx_np[i:i + step], pol_np[i:i + step]) for i in range(0, len(idx_np), step)]
    with mp.get_context("spawn").Pool(procs) as pool:
        m = torch.from_numpy(np.concatenate(pool.map(_quiet_chunk, parts)))
    if cache:
        torch.save(m, cache)
    return m

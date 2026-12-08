"""Sparse embedding_bag first layer must match dense `features()` forward outputs and parameter gradients."""
import copy
import random

import chess
import numpy as np
import torch

from chesster.model import ChessNet, counter_byte, extra_bits, piece_indices


def _sample_batch(n=24, seed=42):
    rng = random.Random(seed)
    boards, reps = [], []
    for _ in range(n):
        b = chess.Board()
        for _ in range(rng.randint(0, 60)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if not b.is_game_over():
            boards.append(b)
            reps.append(rng.choice((0, 1, 2)))
    idx = torch.from_numpy(np.stack([piece_indices(b) for b in boards]))
    ext = torch.tensor([extra_bits(b) for b in boards], dtype=torch.uint8)
    cnt = torch.tensor([counter_byte(b.halfmove_clock, r) for b, r in zip(boards, reps)], dtype=torch.uint8)
    return idx, ext, cnt


def test_sparse_matches_dense_forward_and_gradients():
    torch.manual_seed(0)
    idx, ext, cnt = _sample_batch()
    configs = [
        dict(hidden=(64, 32, 32), quantize="none", extra=False, counters=False, kbuckets=None, unc=False),
        dict(hidden=(64, 32, 32), quantize="hidden", extra=True, counters=False, kbuckets=None, unc=True),
        dict(hidden=(128, 32, 32), quantize="trunk", extra=True, counters=True, kbuckets="kb8", unc=True),
        dict(hidden=(128, 32, 32), quantize="hidden", extra=True, counters=True, kbuckets="kb8", unc=False),
    ]
    for cfg in configs:
        net_dense = ChessNet(**cfg, group=64)
        net_sparse = copy.deepcopy(net_dense)

        vd, pd, ud = net_dense.forward_all(net_dense.features(idx, ext if cfg["extra"] else None, cnt if cfg["counters"] else None))
        vs, ps, us = net_sparse.forward_sparse_all(idx, ext if cfg["extra"] else None, cnt if cfg["counters"] else None)

        assert (vd - vs).abs().max().item() < 1e-5, cfg
        assert (pd - ps).abs().max().item() < 1e-5, cfg
        if cfg["unc"]:
            assert (ud - us).abs().max().item() < 1e-5, cfg

        loss_d = vd.sum() + 0.1 * pd.sum() + (ud.sum() if cfg["unc"] else 0.0)
        loss_s = vs.sum() + 0.1 * ps.sum() + (us.sum() if cfg["unc"] else 0.0)
        loss_d.backward()
        loss_s.backward()

        for (n1, p1), (n2, p2) in zip(net_dense.named_parameters(), net_sparse.named_parameters()):
            assert n1 == n2
            diff = (p1.grad - p2.grad).abs().max().item()
            assert diff < 1e-5, f"{cfg} param {n1}: grad diff {diff}"

"""Two-headed net: 768 piece-square inputs (side-to-move perspective) -> win-probability logit + 4096-way move logits.

Positions are stored as up to 32 piece indices (pad = 768) and expanded to dense inputs on the device per batch.
Policy index = from_square * 64 + to_square, in the side-to-move frame (squares flipped for Black; promotions collapse).
"""
import contextlib
import math

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import bitlinear
from .bitlinear import BitLinear, quant_weight

PAD = 768
MAXP = 32
POLICY = 4096
EXTRA = 12  # optional inputs after the 768 piece-square ones: 4 castling rights + 8 en-passant files
COUNTERS = 12  # optional, after EXTRA: halfmove clock in 10 buckets (0-9, 10-19, ... 90+) + repetition (seen once, seen 2+ times)
OWN_KING = 5 * 64  # piece index of the side to move's king on a1 (planes 0-5 are the side to move's pieces)


def _kb8():
    """8 king buckets by the own king's square, in the side-to-move frame (rank 1 = own back rank): the back rank in file
    pairs (a-b, c-d, e-f, g-h, where castled and uncastled kings sit), the second rank in halves, ranks 3-4, ranks 5-8."""
    return [(f // 2) if r == 0 else 4 + f // 4 if r == 1 else 6 if r < 4 else 7 for r in range(8) for f in range(8)]


# King-bucket maps (square -> bucket). Not mirrored left-right: the side to move's view is already a fixed frame.
KING_BUCKETS = {"kb8": _kb8()}


def counter_byte(hm, rep):
    """Halfmove clock and repetition count packed as one byte per row: bucket min(hm // 10, 9) | min(rep, 2) << 4.
    Works on ints and on tensors."""
    if isinstance(hm, torch.Tensor):
        return ((hm.long() // 10).clamp(max=9) | (rep.long().clamp(max=2) << 4)).to(torch.uint8)
    return min(hm // 10, 9) | min(rep, 2) << 4


def piece_indices(board: chess.Board) -> np.ndarray:
    """Active feature indices from the side-to-move's point of view (board is mirrored for Black)."""
    if board.turn == chess.BLACK:
        board = board.mirror()
    idx = np.full(MAXP, PAD, dtype=np.int16)
    for i, (sq, p) in enumerate(board.piece_map().items()):
        idx[i] = (0 if p.color == chess.WHITE else 6) * 64 + (p.piece_type - 1) * 64 + sq
    return idx


def extra_bits(board: chess.Board) -> int:
    """Castling and en-passant byte in the side-to-move view (same layout as data.fast_extra)."""
    us, them = board.turn, not board.turn
    x = (int(board.has_kingside_castling_rights(us)) | int(board.has_queenside_castling_rights(us)) << 1
         | int(board.has_kingside_castling_rights(them)) << 2 | int(board.has_queenside_castling_rights(them)) << 3)
    if board.ep_square is not None:
        f = chess.square_file(board.ep_square)
        r = 4 if us == chess.WHITE else 3  # rank of a pawn that could capture
        for df in (-1, 1):
            if 0 <= f + df < 8 and board.piece_at(chess.square(f + df, r)) == chess.Piece(chess.PAWN, us):
                x |= (f + 1) << 4
    return x


def king_bucket(idx: torch.Tensor, kmap: torch.Tensor) -> torch.Tensor:
    """Bucket of the side to move's king for each row of piece indices."""
    i = idx.long()
    own_king = (i >= OWN_KING) & (i < OWN_KING + 64)
    ksq = torch.where(own_king, i - OWN_KING, torch.zeros_like(i)).amax(dim=1)
    return kmap[ksq]


def densify(idx: torch.Tensor, ext: torch.Tensor = None, cnt: torch.Tensor = None, kmap: torch.Tensor = None,
            factor: bool = True) -> torch.Tensor:
    """Dense 0/1 inputs: 768 piece-square columns, plus 12 castling/en-passant columns when `ext` (one byte per row) is given,
    plus 12 counter columns when `cnt` (counter_byte per row) is given as well.
    With `kmap` (king buckets): the 768 columns become [768 shared "factor" columns][768 per bucket x n buckets], each piece
    set in the shared block and in its king's bucket block. The factor block lets rarely seen buckets learn from all
    positions; export adds it into every bucket, so the engine sees only the bucket blocks (`factor=False` gives that form)."""
    n = idx.shape[0]
    if kmap is None:
        x = torch.zeros(n, PAD + 1, device=idx.device)
        x.scatter_(1, idx.long(), 1.0)
        x = x[:, :PAD]
    else:
        nb = int(kmap.max()) + 1
        lead = PAD if factor else 0
        width = lead + PAD * nb
        i = idx.long()
        valid = i < PAD
        b = king_bucket(idx, kmap)[:, None]
        x = torch.zeros(n, width + 1, device=idx.device)
        x.scatter_(1, torch.where(valid, lead + i + PAD * b, torch.full_like(i, width)), 1.0)
        if factor:
            x.scatter_(1, torch.where(valid, i, torch.full_like(i, width)), 1.0)
        x = x[:, :width]
    if ext is None:
        return x
    e = ext.long()
    cast = ((e[:, None] >> torch.arange(4, device=e.device)) & 1).float()
    ep = torch.zeros(len(e), 9, device=e.device)
    ep.scatter_(1, (e >> 4)[:, None], 1.0)
    parts = [x, cast, ep[:, 1:]]
    if cnt is not None:
        c = cnt.long()
        hm = torch.zeros(len(c), 10, device=c.device)
        hm.scatter_(1, (c & 15).clamp(max=9)[:, None], 1.0)
        rep = torch.zeros(len(c), 3, device=c.device)
        rep.scatter_(1, (c >> 4).clamp(max=2)[:, None], 1.0)
        parts += [hm, rep[:, 1:]]
    return torch.cat(parts, dim=1)


def move_index(move: chess.Move, black_to_move: bool) -> int:
    f, t = move.from_square, move.to_square
    if black_to_move:
        f, t = f ^ 56, t ^ 56
    return f * 64 + t


def legal_mask(board: chess.Board) -> np.ndarray:
    m = np.zeros(POLICY, dtype=bool)
    for mv in board.legal_moves:
        m[move_index(mv, board.turn == chess.BLACK)] = True
    return m


class ChessNet(nn.Module):
    """quantize: 'none' = fp32 baseline; 'hidden' = ternary hidden layers, fp first layer and heads;
    'trunk' = every trunk layer ternary, the first (accumulator) layer included, heads fp (2026-11-16: the wide first layer holds
    almost all the connections; ternary there means {-1, 0, +1} links from each piece-square to each neuron);
    'all' = every layer ternary (heads too)."""

    def __init__(self, hidden=(1024, 512, 256), quantize="hidden", group=64, extra=False, act_unsigned=False, counters=False,
                 kbuckets=None, unc=False):
        """extra: 12 more inputs (castling rights, en-passant file). act_unsigned: quantise the non-negative post-ReLU
        activations to 0..255 instead of -127..127, which doubles their resolution. counters: 12 more inputs after those
        (halfmove-clock bucket, repetition); needs extra, so the engine can tell nets apart by input count (768 / 780 / 792).
        kbuckets: name of a king-bucket map in KING_BUCKETS (piece-square inputs per bucket of the own king, plus a shared
        factor block that export folds in; the engine reads the map from the net file)."""
        super().__init__()
        if counters and not extra:
            raise ValueError("counters needs extra (castling / en-passant inputs)")
        self.hidden, self.quantize, self.group = tuple(hidden), quantize, group
        self.extra, self.act_unsigned, self.counters = bool(extra), bool(act_unsigned), bool(counters)
        self.kbuckets = kbuckets or None
        kmap = KING_BUCKETS[kbuckets] if kbuckets else [0] * 64
        self.n_buckets = max(kmap) + 1 if kbuckets else 0
        self.register_buffer("kmap", torch.tensor(kmap, dtype=torch.long), persistent=False)
        self.inputs = PAD * (1 + self.n_buckets) + (EXTRA if extra else 0) + (COUNTERS if counters else 0)
        dims = [self.inputs, *hidden]

        def make(a, b, tern, act):
            return BitLinear(a, b, mode="ternary" if tern else "fp", group=group if a % group == 0 else a,
                             act_bits=8 if tern and act else 0, act_unsigned=act_unsigned)

        layers = []
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            tern = quantize in ("all", "trunk") or (quantize == "hidden" and i > 0)
            layers += [make(a, b, tern, act=i > 0), nn.ReLU()]
        self.trunk = nn.Sequential(*layers)
        head_tern = quantize == "all"
        self.value_head = make(hidden[-1], 1, head_tern, act=True)
        self.policy_head = make(hidden[-1], POLICY, head_tern, act=True)
        # Uncertainty probe (2026-11-16): predicts how far the value is from its target, |sigmoid(value) - label|, from the trunk's
        # features with gradients stopped, so it cannot change the value net. Meant to scale pruning margins.
        self.unc = bool(unc)
        if self.unc:
            self.unc_head = nn.Sequential(nn.Linear(hidden[-1], 16), nn.ReLU(), nn.Linear(16, 1))

    def forward_all(self, x):
        """(value logit, policy logits, uncertainty in win-probability units or None)."""
        h = self.trunk(x)
        u = torch.sigmoid(self.unc_head(h.detach().float()).squeeze(-1)) if self.unc else None
        return self.value_head(h).squeeze(-1), self.policy_head(h), u

    def sparse_indices(self, idx: torch.Tensor, ext: torch.Tensor = None, cnt: torch.Tensor = None) -> torch.Tensor:
        """Compact active feature indices [N, K] with padding mapped to `self.inputs` (avoids dense materialisation)."""
        if self.extra and ext is None:
            raise ValueError("this net needs the castling/en-passant byte (datasets built before 2026-11-12 lack it)")
        if self.counters and cnt is None:
            raise ValueError("this net needs the counter byte (halfmove clock, repetition): only game-based datasets have it")
        pad_id = self.inputs
        i = idx.long()
        valid = i < PAD
        if self.n_buckets:
            kmap = self.kmap.to(idx.device)
            b = king_bucket(idx, kmap)[:, None]
            parts = [torch.where(valid, i, pad_id), torch.where(valid, PAD + i + PAD * b, pad_id)]
            piece_width = PAD * (1 + self.n_buckets)
        else:
            parts = [torch.where(valid, i, pad_id)]
            piece_width = PAD
        if self.extra:
            e = ext.long()
            bits = torch.arange(4, device=e.device)
            cast_idx = torch.where(((e[:, None] >> bits) & 1).bool(), piece_width + bits, pad_id)
            ep_val = e >> 4
            ep_idx = torch.where(ep_val > 0, piece_width + 4 + (ep_val - 1).clamp(min=0), pad_id)[:, None]
            parts += [cast_idx, ep_idx]
        if self.counters:
            c = cnt.long()
            cnt_base = piece_width + EXTRA
            hm_idx = (cnt_base + (c & 15).clamp(max=9))[:, None]
            rep_val = (c >> 4).clamp(max=2)
            rep_idx = torch.where(rep_val > 0, cnt_base + 10 + (rep_val - 1).clamp(min=0), pad_id)[:, None]
            parts += [hm_idx, rep_idx]
        return torch.cat(parts, dim=1)

    def _first_sparse(self, idx: torch.Tensor, ext: torch.Tensor = None, cnt: torch.Tensor = None) -> torch.Tensor:
        """First layer computed directly from sparse active indices via `embedding_bag` (equivalent to `trunk[0](features(...))`)."""
        all_idx = self.sparse_indices(idx, ext, cnt)
        first = self.trunk[0]
        if first.mode == "ternary":
            cm = torch.autocast("cuda", enabled=False) if (bitlinear.FP32_QUANT and all_idx.is_cuda) else contextlib.nullcontext()
            with cm:
                w = (first._frozen if first._frozen is not None
                     else quant_weight(first.weight.float() if (bitlinear.FP32_QUANT and all_idx.is_cuda) else first.weight, first.group)[0])
                w_pad = torch.cat([w.t(), w.new_zeros(1, first.out_features)], dim=0)
                out = F.embedding_bag(all_idx, w_pad, mode="sum")
                if first.bias is not None:
                    b = first.bias.float() if (bitlinear.FP32_QUANT and all_idx.is_cuda) else first.bias
                    out = out + b
                return out
        w = first.weight
        b = first.bias
        if all_idx.is_cuda and torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
            w = w.to(dtype)
            b = None if b is None else b.to(dtype)
        w_pad = torch.cat([w.t(), w.new_zeros(1, first.out_features)], dim=0)
        out = F.embedding_bag(all_idx, w_pad, mode="sum")
        return out + b if b is not None else out

    def forward_sparse_all(self, idx: torch.Tensor, ext: torch.Tensor = None, cnt: torch.Tensor = None):
        """Sparse-input equivalent of `forward_all(features(idx, ext, cnt))`."""
        h = self.trunk[1:](self._first_sparse(idx, ext, cnt))
        u = torch.sigmoid(self.unc_head(h.detach().float()).squeeze(-1)) if self.unc else None
        return self.value_head(h).squeeze(-1), self.policy_head(h), u

    def value_sparse(self, idx: torch.Tensor, ext: torch.Tensor = None, cnt: torch.Tensor = None) -> torch.Tensor:
        """Sparse-input equivalent of `value(features(idx, ext, cnt))`."""
        return self.value_head(self.trunk[1:](self._first_sparse(idx, ext, cnt))).squeeze(-1)

    def value(self, x):
        return self.value_head(self.trunk(x)).squeeze(-1)

    def forward(self, x):
        h = self.trunk(x)
        return self.value_head(h).squeeze(-1), self.policy_head(h)

    def config(self):
        return dict(hidden=list(self.hidden), quantize=self.quantize, group=self.group, extra=self.extra,
                    act_unsigned=self.act_unsigned, counters=self.counters, kbuckets=self.kbuckets, unc=self.unc)

    @staticmethod
    def from_config(cfg):
        return ChessNet(tuple(cfg["hidden"]), cfg["quantize"], cfg["group"], cfg.get("extra", False), cfg.get("act_unsigned", False),
                        cfg.get("counters", False), cfg.get("kbuckets"), cfg.get("unc", False))

    def features(self, idx, ext=None, cnt=None):
        """Dense inputs for this net from stored rows; the castling/en-passant byte is used only by nets built with extra,
        the counter byte (counter_byte) only by nets built with counters."""
        if self.extra and ext is None:
            raise ValueError("this net needs the castling/en-passant byte (datasets built before 2026-11-12 lack it)")
        if self.counters and cnt is None:
            raise ValueError("this net needs the counter byte (halfmove clock, repetition): only game-based datasets have it")
        return densify(idx, ext if self.extra else None, cnt if self.counters else None,
                       self.kmap.to(idx.device) if self.n_buckets else None)

    def _bitlinears(self):
        return [m for m in self.modules() if isinstance(m, BitLinear)]

    def ternary_fraction(self):
        zeros = total = 0
        for m in self._bitlinears():
            if m.mode == "ternary":
                q, _, _ = m.export()
                zeros += (q == 0).sum().item()
                total += q.numel()
        return zeros / total if total else float("nan")

    def storage_bytes(self):
        """(fp32 bytes of this model, packed bytes if ternary layers are stored at log2(3) bits + fp16 group scales)."""
        fp32 = packed = 0
        for m in self._bitlinears():
            n = m.weight.numel()
            fp32 += 4 * (n + m.out_features)
            if m.mode == "ternary":
                packed += math.ceil(n * math.log2(3) / 8) + 2 * (n // m.group) + 2 * m.out_features
            else:
                packed += 4 * (n + m.out_features)
        return fp32, packed


ValueNet = ChessNet  # old name

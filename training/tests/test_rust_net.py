"""The Rust evaluation must match PyTorch's on the same net and positions (all three variants, plus a trained net if present).

    cargo build --release && python training/tests/test_rust_net.py     (from the repository root)

"""
import os
import random
import subprocess
import sys
import tempfile

import chess
import copy
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chesster.bitlinear import BitLinear, quant_weight  # noqa: E402
from chesster.export import export, load  # noqa: E402
from chesster.model import ChessNet, counter_byte, extra_bits, piece_indices  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(os.path.dirname(ROOT), "target", "release", "chesster" + (".exe" if os.name == "nt" else ""))


def positions(n, seed=0):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randint(0, 120)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if not b.is_game_over():
            out.append(b.fen())
    return out


def int16_first_layer(net):
    """Copy of `net` whose first layer is what the Rust core uses: effective weights rounded to int16 (scale max|w| / 32767),
    bias rounded in the same units, no activation quantisation (the first layer never has it)."""
    q = copy.deepcopy(net)
    first = q.trunk[0]
    with torch.no_grad():
        w = first.weight if first.mode == "fp" else quant_weight(first.weight, first.group)[0]
        s0 = w.abs().max() / 32767
        lin = BitLinear(first.in_features, first.out_features, mode="fp")
        lin.weight.copy_((w / s0).round() * s0)
        lin.bias.copy_((first.bias / s0).round() * s0)
    q.trunk[0] = lin
    return q.eval()


def values(net, fens, reps):
    with torch.no_grad():
        boards = [chess.Board(f) for f in fens]
        ext = torch.tensor([extra_bits(b) for b in boards], dtype=torch.uint8)
        cnt = torch.tensor([counter_byte(b.halfmove_clock, r) for b, r in zip(boards, reps)], dtype=torch.uint8)
        x = net.features(torch.from_numpy(np.stack([piece_indices(b) for b in boards])), ext, cnt)
        return net.value(x).float().tolist()


def check(net, fens, label, reps=None):
    reps = reps or [0] * len(fens)
    path = os.path.join(tempfile.mkdtemp(), "n.chnet")
    export(net, path)
    lines = [f"{f} | {r}" for f, r in zip(fens, reps)]
    out = subprocess.run([EXE, "eval", path], input="\n".join(lines), capture_output=True, text=True, check=True).stdout.split()
    got = [float(x) for x in out]
    assert len(got) == len(fens)
    ref = values(int16_first_layer(net), fens, reps)
    flt = values(net, fens, reps)
    d = [abs(a - b) for a, b in zip(got, ref)]
    df = [abs(a - b) for a, b in zip(got, flt)]
    print(f"{label}: vs int16-first-layer torch: max {max(d):.2e}, mean {sum(d) / len(d):.2e} | "
          f"vs float torch (quantisation effect): max {400 * max(df):.2f} cp, mean {400 * sum(df) / len(df):.3f} cp")
    # Same arithmetic up to float summation order. A rare larger difference (~1e-3) is an activation on the int8 rounding
    # boundary rounding the other way, so the max bound is loose and the mean tight.
    assert max(d) < 5e-3 and sum(d) / len(d) < 1e-4, label


def check_kb(net, fens, label):
    """King-bucket nets: the engine adds the shared factor block into each bucket and rounds the merged weights to int16, so
    the reference does the same (merged inputs, merged int16 weights), then runs the rest of the PyTorch net."""
    from chesster.export import merged_first_layer
    from chesster.model import densify

    path = os.path.join(tempfile.mkdtemp(), "n.chnet")
    export(net, path)
    out = subprocess.run([EXE, "eval", path], input="\n".join(f"{f} | 0" for f in fens), capture_output=True, text=True,
                         check=True).stdout.split()
    got = [float(x) for x in out]
    with torch.no_grad():
        boards = [chess.Board(f) for f in fens]
        idx = torch.from_numpy(np.stack([piece_indices(b) for b in boards]))
        ext = torch.tensor([extra_bits(b) for b in boards], dtype=torch.uint8) if net.extra else None
        first = net.trunk[0]
        w = merged_first_layer(net, first.weight if first.mode == "fp" else quant_weight(first.weight, first.group)[0])
        s0 = w.abs().max() / 32767
        h = densify(idx, ext, None, net.kmap, factor=False) @ ((w / s0).round() * s0).t() + (first.bias / s0).round() * s0
        ref = net.value_head(net.trunk[1:](h)).squeeze(-1).tolist()
        flt = net.value(net.features(idx, ext)).tolist()
    d = [abs(a - b) for a, b in zip(got, ref)]
    df = [abs(a - b) for a, b in zip(got, flt)]
    print(f"{label}: vs merged int16 torch: max {max(d):.2e}, mean {sum(d) / len(d):.2e} | vs float torch: max {400 * max(df):.2f} cp, "
          f"mean {400 * sum(df) / len(df):.3f} cp")
    assert len(got) == len(fens) and max(d) < 5e-3 and sum(d) / len(d) < 1e-4, label


def main():
    torch.manual_seed(0)
    fens = positions(500)
    for q in ("none", "hidden", "all"):
        net = ChessNet((256, 128, 64), q, group=64).eval()
        for p in net.parameters():  # spread the random outputs so a mismatch cannot hide in near-constant values
            p.data.mul_(3)
        check(net, fens, f"random {q} 256-128-64")
    check(ChessNet((1024, 512, 256), "hidden", 64).eval(), fens, "random hidden 1024-512-256")
    check(ChessNet((1024, 32, 32), "hidden", 64).eval(), fens, "random hidden 1024-32-32 (narrow layers: group = width)")
    # castling / en-passant inputs (780) and unsigned 0..255 activations, alone and together; the FENs carry both kinds of state
    fens_ep = fens + ["rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 2",
                      "r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1", "r3k2r/8/8/8/8/8/8/R3K2R b Qk - 0 1"]
    for shape, extra, uns in (((256, 128, 64), True, False), ((256, 128, 64), False, True), ((1024, 32, 32), True, True), ((256, 128, 64), True, True)):
        net = ChessNet(shape, "hidden", 64, extra=extra, act_unsigned=uns).eval()
        for p in net.parameters():
            p.data.mul_(3)
        check(net, fens_ep, f"random hidden {'-'.join(map(str, shape))} extra={extra} unsigned={uns}")
    # halfmove-clock and repetition inputs (792): FENs with every clock bucket (random play gives many), plus high clocks, and a
    # random repetition count per position (the engine takes it from the game history; here it is passed in)
    rng = random.Random(5)
    hi = ["8/5k2/8/3R4/8/8/2r5/5K2 w - - 99 120", "8/5k2/8/3R4/8/8/2r5/5K2 b - - 100 120", "8/8/4k3/8/8/4K3/8/7Q w - - 57 90"]
    fens_c = fens_ep + hi
    reps = [rng.choice((0, 0, 1, 2)) for _ in fens_c]
    for shape, uns in (((256, 128, 64), False), ((1024, 32, 32), True)):
        net = ChessNet(shape, "hidden", 64, extra=True, act_unsigned=uns, counters=True).eval()
        for p in net.parameters():
            p.data.mul_(3)
        check(net, fens_c, f"random hidden {'-'.join(map(str, shape))} extra+counters unsigned={uns}", reps)
    # king buckets (8, kb8), alone and with castling inputs and unsigned activations; positions with kings on many squares
    for shape, extra, uns in (((256, 128, 64), False, False), ((1024, 32, 32), True, True)):
        net = ChessNet(shape, "hidden", 64, extra=extra, act_unsigned=uns, kbuckets="kb8").eval()
        for p in net.parameters():
            p.data.mul_(3)
        check_kb(net, fens_ep, f"random hidden {'-'.join(map(str, shape))} kb8 extra={extra} unsigned={uns}")
    for ck in ("out/ternary-hidden.pt", "out/fp32.pt", "out/run5/run5d-ternary-hidden.pt"):
        if os.path.exists(os.path.join(ROOT, ck)):
            check(load(os.path.join(ROOT, ck)), fens, f"trained {ck}")
    print("OK")


if __name__ == "__main__":
    main()

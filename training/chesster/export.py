"""Export a trained checkpoint to the binary format the Rust core reads (value path only; the policy head is not used by search yet).

    python -m chesster.export out/ternary-hidden.pt out/ternary-hidden.chnet

    python -m chesster.export --info X.pt      # what a checkpoint is (run, settings, final metrics), without exporting

Format (little-endian), version 2 (version 1, b"CHSTNET1", had no n_in and no act_unsigned field; the engine reads both):
    b"CHSTNET2", u32 n_layers (after the first), u32 h0, u32 n_in (768, 780 with castling / en-passant inputs, 792 with halfmove / repetition inputs too)
    first layer (the accumulator): f32 W[n_in][h0] (one row per input feature, ternary layers already scaled), f32 b[h0]
    then per layer (trunk layers 2.., then the value head):
        u32 kind (0 = fp, 1 = ternary), u32 in, u32 out, u32 group, u32 act_bits, u32 act_unsigned (levels 0..255 if 1)
        fp:      f32 W[out][in], f32 b[out]
        ternary: i8 q[out][in] in {-1, 0, 1}, f32 scale[out][in / group], f32 b[out]
Every later layer is: ReLU, activation quantisation if act_bits (absmax per vector, round half to even), then the matmul.
Version 3 (b"CHSTNET3", king-bucket nets): as version 2, with u32 n_buckets and u8 kmap[64] after n_in; n_in = 768 x n_buckets
(+ 12 + 12), the shared factor block already added into each bucket (merged_first_layer).
"""
import argparse
import struct

import numpy as np
import torch

from .bitlinear import quant_weight
from .model import PAD, ChessNet

MAGIC = b"CHSTNET2"
MAGIC_KB = b"CHSTNET3"  # version 2 plus, after n_in: u32 n_buckets, u8 kmap[64] (king-bucket nets only)


def merged_first_layer(net, w0):
    """First-layer weights in the engine's input order. Without king buckets: unchanged. With them, the trainer's inputs are
    [768 factor][768 x n buckets][extras]; the engine's are [768 x n buckets][extras], with the factor added into each bucket."""
    if not net.n_buckets:
        return w0
    f = w0[:, :PAD]
    blocks = [w0[:, PAD * (1 + k):PAD * (2 + k)] + f for k in range(net.n_buckets)]
    return torch.cat(blocks + [w0[:, PAD * (1 + net.n_buckets):]], dim=1)


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = ChessNet.from_config(ckpt["config"])
    net.load_state_dict(ckpt["state"])
    return net.eval()


@torch.no_grad()
def export(net, out_path):
    first = net.trunk[0]
    w0 = first.weight if first.mode == "fp" else quant_weight(first.weight, first.group)[0]
    w0 = merged_first_layer(net, w0)
    layers = list(net.trunk[2::2]) + [net.value_head]
    with open(out_path, "wb") as f:
        f.write((MAGIC_KB if net.n_buckets else MAGIC) + struct.pack("<III", len(layers), first.out_features, w0.shape[1]))
        if net.n_buckets:
            f.write(struct.pack("<I", net.n_buckets) + bytes(int(b) for b in net.kmap.tolist()))
        f.write(np.ascontiguousarray(w0.t().numpy(), dtype="<f4").tobytes())
        f.write(first.bias.numpy().astype("<f4").tobytes())
        for m in layers:
            tern = m.mode != "fp"
            f.write(struct.pack("<6I", int(tern), m.in_features, m.out_features, m.group, m.act_bits,
                                int(bool(m.act_bits) and m.act_unsigned)))
            if tern:
                _, q, scale = quant_weight(m.weight, m.group)
                f.write(q.numpy().astype(np.int8).tobytes())
                f.write(scale.numpy().astype("<f4").tobytes())
            else:
                f.write(m.weight.numpy().astype("<f4").tobytes())
            f.write(m.bias.numpy().astype("<f4").tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out", nargs="?")
    p.add_argument("--info", action="store_true", help="print what the checkpoint is and stop")
    a = p.parse_args()
    if a.info or not a.out:
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        print("config:", ck["config"])
        print("meta:  ", ck.get("meta", "none (trained before 2026-11-12; identify by shape and validation metrics)"))
        return
    export(load(a.checkpoint), a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

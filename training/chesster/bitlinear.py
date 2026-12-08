"""Ternary {-1, 0, +1} linear layer (BitNet b1.58 recipe) with a full-precision switch.

Weights: scale = mean|W| (per group of `group` input weights), W~ = clip(round(W/scale), -1, 1).
Activations: absmax int8 per row.
Backward: straight-through estimator, so the full-precision shadow weights get the gradients.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def ste(x_q, x):
    """Forward uses x_q, backward passes gradients to x unchanged."""
    return x + (x_q - x).detach()


def quant_weight(w, group):
    out_f, in_f = w.shape
    g = w.view(out_f, in_f // group, group)
    scale = g.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
    q = (g / scale).round().clamp(-1, 1)
    return ste(q * scale, g).view(out_f, in_f), q.view(out_f, in_f).to(torch.int8), scale.squeeze(-1)


def quant_act(x, bits=8, unsigned=False):
    """Per-row absmax quantisation. unsigned: levels 0..2^bits-1 for non-negative inputs (after ReLU), else -qmax..qmax."""
    qmax = 2 ** bits - 1 if unsigned else 2 ** (bits - 1) - 1
    s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / qmax
    return ste((x / s).round().clamp(0 if unsigned else -qmax, qmax) * s, x)


# The quantised path (activation rounding and the ternary matmul) runs in fp32 even under fp16 autocast, so training rounds
# exactly as the engine does. Set False only to reproduce nets trained before 2026-11-12 (trainer --fp16-quant).
FP32_QUANT = True


class BitLinear(nn.Linear):
    """mode='fp' behaves as nn.Linear; mode='ternary' trains/infers with ternary weights."""

    def __init__(self, in_features, out_features, mode="ternary", group=None, act_bits=8, bias=True, act_unsigned=False):
        super().__init__(in_features, out_features, bias=bias)
        self.mode = mode
        self.group = group or in_features
        self.act_bits = act_bits
        self.act_unsigned = act_unsigned
        assert in_features % self.group == 0
        self._frozen = None

    @torch.no_grad()
    def freeze(self):
        """Inference only: quantise the weights once instead of on every call. Do not train after this."""
        if self.mode == "ternary":
            self._frozen = quant_weight(self.weight, self.group)[0].detach()

    def forward(self, x):
        if self.mode == "fp":
            return F.linear(x, self.weight, self.bias)
        if FP32_QUANT and x.is_cuda:
            with torch.autocast("cuda", enabled=False):
                return self._ternary(x.float())
        return self._ternary(x)

    def _ternary(self, x):
        w = self._frozen if self._frozen is not None else quant_weight(self.weight, self.group)[0]
        if self.act_bits:
            x = quant_act(x, self.act_bits, self.act_unsigned)
        return F.linear(x, w, self.bias)

    @torch.no_grad()
    def export(self):
        """Packed inference form: int8 ternary matrix + per-group fp scales."""
        _, q, scale = quant_weight(self.weight, self.group)
        return q, scale, self.bias

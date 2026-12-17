"""Numerical check for review item D: parameter counts, operation counts, memory, latency bounds.

Run:  uv run --with numpy --with scipy --with torch python checks/complexity.py
Writes its printed results to checks/complexity.out (next to this file).

Everything here is a count from formulas or from the shapes of PyTorch modules.
Nothing is timed: no latency is measured by this script.

Symbols: B batch size, T sequence length, d input features, h hidden units, L stacked
unidirectional LSTM layers without projection, N training examples, E epochs.
One MAC is one multiply-accumulate (2 FLOPs).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent

# Configuration stated in the paper (Implementation Details).
T, D, H, L = 24, 50, 64, 2
# Head outputs: price, volatility, 5 regime classes (the simulator's five states, item M2; author's
# decision of 2026-12-17, docs/protocol-m1.md Sec. 13), confidence. Linear heads are an
# ASSUMPTION. v1 assumed 6 regime classes (9 outputs, 80,201 parameters); printed for the record.
N_REGIMES = 5
N_REGIMES_V1 = 6
HEAD_OUTPUTS = 2 + N_REGIMES + 1
BATCH_TRAIN = 32  # batch size quoted by v1 for its training memory figure

lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def lstm_params(d: int, h: int, layers: int, bias_vectors: int = 2) -> int:
    """PyTorch keeps two bias vectors per gate; the textbook cell keeps one."""
    return sum(4 * (h * ((d if k == 0 else h) + h) + bias_vectors * h) for k in range(layers))


def lstm_macs(t: int, d: int, h: int, layers: int) -> int:
    """Matrix-vector MACs of one forward pass, one example (element-wise ops excluded)."""
    return t * 4 * h * ((d + h) + (layers - 1) * 2 * h)


def attention_params(h: int) -> int:
    """Single-head scaled dot-product self-attention on the h-dimensional outputs, with bias."""
    return 4 * (h * h + h)


def attention_macs(t: int, h: int) -> int:
    """Q, K, V and output projections (4 T h^2) + scores and weighted sum (2 T^2 h)."""
    return 4 * t * h * h + 2 * t * t * h


def instrumented_forward(lstm: torch.nn.LSTM, x: np.ndarray) -> tuple[np.ndarray, int]:
    """LSTM forward pass in numpy from the module's weights, counting matrix-vector MACs."""
    weights = {n: p.detach().numpy() for n, p in lstm.named_parameters()}
    macs = 0
    seq = x
    for k in range(lstm.num_layers):
        w_in, w_h = weights[f"weight_ih_l{k}"], weights[f"weight_hh_l{k}"]
        bias = weights[f"bias_ih_l{k}"] + weights[f"bias_hh_l{k}"]
        h = np.zeros(lstm.hidden_size)
        c = np.zeros(lstm.hidden_size)
        out = []
        for x_t in seq:
            z = w_in @ x_t + w_h @ h + bias
            macs += w_in.size + w_h.size
            i, f, g, o = np.split(z, 4)
            sig = lambda a: 1.0 / (1.0 + np.exp(-a))
            c = sig(f) * c + sig(i) * np.tanh(g)
            h = sig(o) * np.tanh(c)
            out.append(h)
        seq = np.array(out)
    return seq, macs


def numel(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

say("1. LSTM parameter count: formula vs torch.nn.LSTM")
for d, h, layers in [(D, H, L), (D, H, 1), (D, 200, 1), (7, 13, 3)]:
    formula = lstm_params(d, h, layers)
    module = numel(torch.nn.LSTM(d, h, layers))
    assert formula == module
    say(f"   d={d} h={h} L={layers}: formula {formula:,}  torch {module:,}  "
        f"textbook (one bias per gate) {lstm_params(d, h, layers, 1):,}")

say()
say("2. LSTM forward MACs, one example: formula vs instrumented forward pass")
for t, d, h, layers in [(T, D, H, L), (T, D, H, 1), (1000, D, 200, 1), (11, 7, 13, 3)]:
    module = torch.nn.LSTM(d, h, layers)
    x = np.random.default_rng(0).standard_normal((t, d))
    mine, counted = instrumented_forward(module, x)
    with torch.no_grad():
        ref = module(torch.from_numpy(x))[0].numpy()
    err = float(np.max(np.abs(mine - ref)))
    assert err < 1e-10 and counted == lstm_macs(t, d, h, layers)
    say(f"   T={t} d={d} h={h} L={layers}: formula {lstm_macs(t, d, h, layers):,}  "
        f"counted {counted:,}  (outputs match torch within 1e-10)")

say()
say("3. Attention and linear heads (assumed layout)")
attention = torch.nn.MultiheadAttention(H, 1)
heads = torch.nn.Linear(H, HEAD_OUTPUTS)
assert numel(attention) == attention_params(H) and numel(heads) == HEAD_OUTPUTS * (H + 1)
encoder_p = lstm_params(D, H, L)
total_p = encoder_p + numel(attention) + numel(heads)
say(f"   attention parameters: formula {attention_params(H):,}  torch {numel(attention):,}")
say(f"   head parameters ({HEAD_OUTPUTS} outputs): {numel(heads):,}")
say(f"   encoder + attention + heads: {total_p:,}")
v1_head = (2 + N_REGIMES_V1 + 1) * (H + 1)
say(f"   (v1's six regime classes: head {2 + N_REGIMES_V1 + 1} outputs, {v1_head:,} parameters; "
    f"total {encoder_p + numel(attention) + v1_head:,}; withdrawn)")
say(f"   attention MACs per example (T={T}, h={H}): {attention_macs(T, H):,}")
say(f"   head MACs per example: {HEAD_OUTPUTS * H:,}")
forward = lstm_macs(T, D, H, L) + attention_macs(T, H) + HEAD_OUTPUTS * H
say(f"   forward MACs per example, total: {forward:,}  (FLOPs about {2 * forward:,})")
say(f"   backward (BPTT) estimate, about 2 x forward MACs: {2 * forward:,}")

say()
say("4. v1 practical example T=1000, d=50, h=200 (single layer)")
say(f"   forward MACs {lstm_macs(1000, 50, 200, 1):,}  FLOPs about "
    f"{2 * lstm_macs(1000, 50, 200, 1):,}")
say(f"   v1 formula T d^2 h + h^3 = {1000 * 50**2 * 200 + 200**3:,}  (v1 text: about 1 billion)")

say()
say("5. Memory, bytes (lower bounds; framework overhead and solver workspace excluded)")


def inference_bytes(b: int) -> int:
    # float32: parameters, inputs, recurrent state (h, c per layer), attention outputs and scores
    return 4 * (total_p + b * T * D + b * 2 * L * H + b * T * H + b * T * T)


def training_bytes(b: int) -> int:
    # float32: parameters, gradients, two Adam moments; inputs; 6 h-vectors per cell for BPTT;
    # attention Q, K, V, output and T x T scores
    return 4 * (4 * total_p + b * T * D + 6 * b * T * L * H + 4 * b * T * H + b * T * T)


say(f"   inference, B=1: {inference_bytes(1):,}")
say(f"   training with Adam, B={BATCH_TRAIN}: {training_bytes(BATCH_TRAIN):,}")
n, scenarios = 100, 10_000
say(f"   portfolio data, float64, 8(n^2 + N_s n), n={n}, N_s={scenarios:,}: "
    f"{8 * (n * n + scenarios * n):,}")

say()
say(f"6. Portfolio example n={n}, N_s={scenarios:,}")
say(f"   dense Cholesky, n^3/3 FLOPs per interior-point iteration: {n**3 / 3:,.0f}")
say(f"   loss evaluation for CVaR, n N_s MACs: {n * scenarios:,}")
say(f"   Rockafellar-Uryasev Schur complement, N_s n^2 MACs per iteration (order): "
    f"{scenarios * n * n:,}")

say()
say("7. Decision interval per level = hard upper bound on decision latency (seconds)")
for name, seconds in [("SPA, daily", 86_400), ("SPA, weekly", 7 * 86_400),
                      ("ELTRA, hourly bars", 3_600), ("EOA, shortest (1 minute)", 60)]:
    say(f"   {name}: {seconds:,}")

text = "\n".join(lines) + "\n"
(HERE / "complexity.out").write_text(text)
print(text, end="")

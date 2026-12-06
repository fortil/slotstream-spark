"""Scalar transliteration of the Qwen4 reference ops (tests only, no numpy).

Loops and `math` only: every function takes Python lists of floats and returns Python floats
or lists of floats, so the vectorized formulas in `qwen4_ref_ops` are checked against an
independent formulation of the same official rules (modeling v5.26.0). Only the ops whose
orientation or grouping can silently flip are transliterated: the grouped and gated norms,
the l2 norm, softplus, the dilated causal conv and one gated delta rule step.
"""
import math

L2_EPS = 1e-6


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def softplus_scalar(x: float) -> float:
    return x if x > 20.0 else math.log1p(math.exp(x))


def rms_grouped(x: list, w: list, eps: float, group: int) -> list:
    """Grouped norm of one row: consecutive chunks of `group` values, then the fold."""
    out = []
    for start in range(0, len(x), group):
        chunk = x[start:start + group]
        var = sum(v * v for v in chunk) / len(chunk)
        inv = 1.0 / math.sqrt(var + eps)
        for v in chunk:
            out.append(v * inv * w[len(out)])
    return out


def rms_gated_scalar(x: list, w: list, gate: list, eps: float) -> list:
    """`w * x / sqrt(mean(x^2) + eps) * sigmoid(gate)` of one row, weight as stored."""
    var = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(var + eps)
    return [w[i] * x[i] * inv * sigmoid(gate[i]) for i in range(len(x))]


def l2norm_scalar(x: list, eps: float = L2_EPS) -> list:
    inv = 1.0 / math.sqrt(sum(v * v for v in x) + eps)
    return [v * inv for v in x]


def causal_conv_scalar(x_new: list, state: list, w: list, dilation: int) -> tuple:
    """Cross-correlation with left padding: `y[t][c] = sum_j w[c][j] *
    concat(state, x_new)[t + S - (K - 1 - j) * dilation][c]`, S = (K - 1) * dilation."""
    t, c, k = len(x_new), len(x_new[0]), len(w[0])
    s = (k - 1) * dilation
    xx = [list(row) for row in state] + [list(row) for row in x_new]
    y = []
    for tt in range(t):
        row = []
        for ci in range(c):
            acc = 0.0
            for j in range(k):
                idx = tt + s - (k - 1 - j) * dilation
                if idx >= 0:
                    acc += w[ci][j] * xx[idx][ci]
            row.append(acc)
        y.append(row)
    return y, xx[len(xx) - s:]


def gdn_step_scalar(state: list, q: list, k: list, v: list, g: list, beta: list) -> tuple:
    """One gated delta rule step per head: decay, read, delta write, read."""
    h, dk, dv = len(q), len(q[0]), len(v[0])
    new = []
    for i in range(h):
        e = math.exp(g[i])
        new.append([[state[i][a][b] * e for b in range(dv)] for a in range(dk)])
    out = []
    for i in range(h):
        kv = [sum(new[i][a][b] * k[i][a] for a in range(dk)) for b in range(dv)]
        delta = [(v[i][b] - kv[b]) * beta[i] for b in range(dv)]
        for a in range(dk):
            for b in range(dv):
                new[i][a][b] += k[i][a] * delta[b]
        out.append([sum(new[i][a][b] * q[i][a] for a in range(dk)) for b in range(dv)])
    return out, new


def silu_scalar(x: float) -> float:
    return x * sigmoid(x)


def rotate_half_scalar(x: list) -> list:
    """The rotate-half of one head: [-x2, x1] over the halves of the FULL width given."""
    half = len(x) // 2
    return [-v for v in x[half:]] + x[:half]


def select_tokens_scalar(p: int, scores: list, ratio: int, budget: int) -> list:
    """The selection for one query: complete groups only, top groups by (score desc, id asc),
    their tokens, then the incomplete tail outside the budget."""
    complete = (p + 1) // ratio
    top = min(budget // ratio, complete)
    groups = sorted(range(complete), key=lambda g: (-scores[g], g))[:top]
    ids = []
    for g in groups:
        ids.extend(range(g * ratio, (g + 1) * ratio))
    ids.extend(range(ratio * complete, p + 1))
    return sorted(ids)


def hc_block_scalar(normed_row: list, w_norm: list, w_down: list, w_up: list,
                    w_inject: list, n: int, eps: float) -> tuple:
    """One token through the hyper-connection block: grouped norm, low-rank mix, stream mean
    and the write gates. normed_row [n * H] -> (mixed [H], inject_weights [n])."""
    h = len(normed_row) // n
    normed = rms_grouped(normed_row, w_norm, eps, h)
    inner = []
    for r in range(len(w_down)):
        d = sum(w_down[r][j] * normed[j] for j in range(len(normed))) / n
        inner.append(silu_scalar(d))
    mix = [sigmoid(sum(w_up[i][r] * inner[r] for r in range(len(inner))))
           for i in range(len(w_up))]
    mixed = [sum(mix[s * h + j] * normed[s * h + j] for s in range(n)) / n for j in range(h)]
    inject = [2.0 * sigmoid(sum(w_inject[s][j] * normed[j] for j in range(len(normed))) / n)
              for s in range(n)]
    return mixed, inject


def ple_gate_scalar(key_row: list, query_row: list) -> float:
    h = len(key_row)
    d = sum(k * q for k, q in zip(key_row, query_row)) / math.sqrt(h)
    if d == 0.0:
        return 0.0
    return math.copysign(math.sqrt(max(abs(d), 1e-6)), d)


def router_topk_scalar(logits: list, k: int) -> tuple:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    total = sum(exps)
    probs = [e / total for e in exps]
    order = sorted(range(len(logits)), key=lambda i: (-probs[i], i))[:k]
    sel = [probs[i] for i in order]
    s = sum(sel)
    return order, [w / s for w in sel]


def swiglu_scalar(x: list, gate: list, up: list, down: list) -> list:
    h = len(x)
    g = [silu_scalar(sum(gate[i][j] * x[j] for j in range(h))) for i in range(len(gate))]
    u = [sum(up[i][j] * x[j] for j in range(h)) for i in range(len(up))]
    return [sum(down[j][i] * g[i] * u[i] for i in range(len(g))) for j in range(len(down))]

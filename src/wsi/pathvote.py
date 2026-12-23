"""CoPath v4, Algorithm 1 and Eqs. (8)-(12). One call per slide."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class PathVoteConfig:
    top_pct: float
    min_conf: float
    rho: float
    lambda_: float
    tau: float
    eta: float

    def __post_init__(self):
        if any(not math.isfinite(x) for x in vars(self).values()):
            raise ValueError("All six voting parameters must be finite.")
        if not 0 < self.top_pct <= 100 or not 0 <= self.min_conf <= 1:
            raise ValueError("Require top_pct in (0,100] and min_conf in [0,1].")
        if self.rho < 0 or self.lambda_ < 0 or self.tau <= 0 or not 0 <= self.eta <= 1:
            raise ValueError("Require rho, lambda >= 0, tau > 0 and eta in [0,1].")


def softmax(z):
    p = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def pathvote(logits, tissue, config):
    """tissue is an N x 3 probability array or a callback taking selected indices.
    Columns are neuropil, Schwannian stroma, other.
    """
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2 or not len(z) or z.shape[1] < 2 or not np.isfinite(z).all():
        raise ValueError("Expected nonempty, finite N x C logits with C >= 2.")
    p = softmax(z)
    confidence = p.max(axis=1)
    k = max(1, math.floor(len(z) * config.top_pct / 100))
    selected = np.argsort(-confidence, kind="stable")[:k]
    selected = selected[confidence[selected] >= config.min_conf]
    if not len(selected):
        raise ValueError("No patch meets min_conf. Algorithm 1 is undefined for an empty set.")
    if callable(tissue):
        q = np.asarray(tissue(selected), dtype=np.float64)
    else:
        q = np.asarray(tissue, dtype=np.float64)
        if q.shape != (len(z), 3):
            raise ValueError("Expected one tissue vector per input patch.")
        q = q[selected]
    if (q.shape != (len(selected), 3) or not np.isfinite(q).all()
            or (q < 0).any() or (q > 1).any()
            or not np.allclose(q.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError("Invalid tissue probabilities for selected patches.")
    chosen = p[selected]
    conf = confidence[selected]
    margin = conf - np.partition(chosen, -2, axis=1)[:, -2]
    prior = q @ np.array([1., 8., 1.])
    weights = conf ** config.rho * (1 + config.lambda_ * margin) * prior
    aggregate = weights @ z[selected]
    scaled = aggregate / config.tau
    if not np.isfinite(scaled).all() or not weights.any():
        raise ValueError("Degenerate voting weights or logits.")
    soft = softmax(scaled)
    hard = np.bincount(chosen.argmax(axis=1), minlength=z.shape[1]) / len(selected)
    prob = (1 - config.eta) * hard + config.eta * soft
    return dict(prediction=int(np.argmax(prob)), probabilities=prob, selected=selected,
                weights=weights, margins=margin, prior=prior, hard=hard, soft=soft,
                logits=aggregate)

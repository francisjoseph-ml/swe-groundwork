"""The arithmetic of unpaired preference training (KTO) on whole runs (2026-11-24), apart from any model so that it
can be checked on CPU (``tests/test_kto_core.py``).

Why KTO: DPO on our own pairs (d31a, v2) showed no gain, and our DPO differed from every published recipe that worked
(docs/RESEARCH_2026-11-24.md). KTO (Ethayarajh et al. 2024, arXiv 2402.01306; multi-turn M-KTO, arXiv 2409.02392;
EntroPO-KTO on Gemma-3-27B SWE-bench Verified 7.1 -> 10.1, arXiv 2509.12434) needs no pairs: every clean solved run is
a desirable example and every failed run of a task the model sometimes solves is an undesirable one.

An example is one run (its sequences in ``native_data``'s form: ``input_ids``, ``loss_spans``, optional ``labels``)
with a label. Its reward is the SUM of log-ratios over the tokens the model wrote (M-KTO, EntroPO: assistant tokens
only; the prompt and tool output are not in ``loss_spans``):

    r = sum over its sequences of (sum_logp_policy(seq) - sum_logp_reference(seq))

The reference point z0 is KTO's KL term, detached (the paper and TRL take no gradient through it). The paper
estimates it from mismatched (input, output) pairs of the batch; a run is its own input, so that estimate does not
exist here, and a second forward per example would double the cost. Modes:

    'token' (default): zbar = max(0, sum of r / sum of trained tokens) over the step's examples, z0_i = zbar * n_i
                       (the batch's mean log-ratio per token, scaled to each run's length: runs differ ~10x in length)
    'run':             z0 = max(0, mean of r) over the step's examples, the same for every example
    'zero':            z0 = 0

Loss of an example (KTO eq. 8, lambda_y - v):

    desirable:    L = lam_d * (1 - sigmoid(beta * (r - z0)))
    undesirable:  L = lam_u * (1 - sigmoid(beta * (z0 - r)))

and dL/dr = -lam_d * beta * s * (1 - s) with s = sigmoid(beta (r - z0)) for a desirable example, +lam_u * beta * s *
(1 - s) with s = sigmoid(beta (z0 - r)) for an undesirable one. Because r is a sum over sequences, the gradient is
taken one sequence at a time, as in ``dpo_core``: pass 1 scores every example of the step without gradients (r, then
z0, then the weights), pass 2 runs each sequence forward and backward alone with its example's weight. Peak memory is
that of one sequence. ``step_backward`` does this; the test compares it with autograd's gradient of the joint loss.

Imbalance (KTO section 4.2, TRL docs): lam_d * n_d / (lam_u * n_u) in [1, 4/3]. ``lambdas`` picks them.
"""

from __future__ import annotations

import contextlib
import math
from typing import Callable, Sequence

from dpo_core import n_trained, run_tokens

__all__ = ['n_trained', 'run_tokens', 'run_sum', 'lambdas', 'reference_points', 'example_terms', 'step_backward',
           'MODES']

MODES = ('token', 'run', 'zero')


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def run_sum(sum_logp: Callable[[dict], object], run: Sequence[dict]) -> float:
    """Summed log-probability of a run's trained tokens, without gradients (called under the caller's no-grad)."""
    assert run_tokens(run) > 0, 'a run without trained tokens'
    return sum(float(sum_logp(s)) for s in run)


def lambdas(n_d: int, n_u: int, ratio: float = 1.0) -> tuple[float, float]:
    """(lam_d, lam_u) with lam_d * n_d / (lam_u * n_u) = ratio (KTO: keep it in [1, 4/3]); the larger is 1."""
    assert n_d > 0 and n_u > 0, 'both kinds of example are needed'
    assert 1.0 <= ratio <= 4 / 3 + 1e-9, f'ratio {ratio} outside KTO\'s [1, 4/3]'
    lam_d = ratio * n_u / n_d          # with lam_u = 1
    if lam_d <= 1.0:
        return lam_d, 1.0
    return 1.0, 1.0 / lam_d


def reference_points(rs: Sequence[float], ns: Sequence[int], mode: str) -> list[float]:
    """z0 of each example of a step, from the rewards ``rs`` and trained-token counts ``ns`` of all its examples."""
    assert mode in MODES, mode
    if mode == 'zero':
        return [0.0] * len(rs)
    if mode == 'run':
        z = max(0.0, sum(rs) / len(rs))
        return [z] * len(rs)
    zbar = max(0.0, sum(rs) / sum(ns))
    return [zbar * n for n in ns]


def example_terms(r: float, z0: float, desirable: bool, beta: float, lam_d: float, lam_u: float) -> dict:
    """Loss, value and gradient weight dL/dr of one example (floats)."""
    if desirable:
        s = sigmoid(beta * (r - z0))
        return {'loss': lam_d * (1 - s), 'v': lam_d * s, 'w': -lam_d * beta * s * (1 - s), 's': s}
    s = sigmoid(beta * (z0 - r))
    return {'loss': lam_u * (1 - s), 'v': lam_u * s, 'w': lam_u * beta * s * (1 - s), 's': s}


def step_backward(sum_logp: Callable[[dict], object], examples: Sequence[dict], refs: Sequence[float], beta: float,
                  lam_d: float, lam_u: float, mode: str = 'token', scale: float | None = None, no_grad=None,
                  nll_weight: float = 0.0) -> list[dict]:
    """One optimizer step's gradients. ``examples``: dicts with ``seqs`` (the run) and ``desirable`` (bool); ``refs``:
    each run's reference sum (``run_sum`` with the adapter off). Pass 1 scores, pass 2 backward per sequence with
    weight w * scale (default 1 / number of examples: the mean loss). ``sum_logp(seq)`` returns the summed
    log-probability of the sequence's trained tokens, a tensor carrying the gradient when called outside
    ``no_grad``. Returns per example: ``example_terms`` plus r, z0, n (trained tokens) and the policy sum."""
    ctx = no_grad or contextlib.nullcontext
    scale = (1.0 / len(examples)) if scale is None else scale
    with ctx():
        pol = [run_sum(sum_logp, e['seqs']) for e in examples]
    ns = [run_tokens(e['seqs']) for e in examples]
    rs = [p - ref for p, ref in zip(pol, refs)]
    zs = reference_points(rs, ns, mode)
    out = []
    for e, p, r, z, n in zip(examples, pol, rs, zs, ns):
        t = example_terms(r, z, bool(e['desirable']), beta, lam_d, lam_u)
        # imitation term on desirable runs (2026-11-28, against likelihood displacement; RPO/DPOP's remedy): loss
        # nll_weight * -(policy sum), so every trained token of a solved run gets weight nll_weight, in the same units
        # as the KTO term's per-token pull |w| (~lam_d * beta / 4 at the start).
        nll = nll_weight if e['desirable'] else 0.0
        for s in e['seqs']:
            (sum_logp(s) * ((t['w'] - nll) * scale)).backward()
        t.update(r=r, z0=z, n=n, policy=p, desirable=bool(e['desirable']), nll_loss=-nll * p)
        out.append(t)
    return out

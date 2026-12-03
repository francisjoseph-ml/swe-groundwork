"""The arithmetic of whole-trajectory preference training (RFT_PLAN 10, 2026-11-22), apart from any model so that
it can be checked on CPU (``tests/test_dpo_core.py``).

A pair is one task's chosen run (solved) and rejected run (failed), each a list of sequences in ``native_data``'s
form (``input_ids``, ``loss_spans``, optional ``labels``). A run's score is the mean log-probability of the tokens
the model wrote in it (length normalisation: failed runs are longer, and summed scores would reward short runs as
such):

    s(run) = sum over its sequences of sum_logp(seq) / n_tokens(run)

Loss of a pair, with policy scores pc, pr and reference scores rc, rr:

    m    = beta * ((pc - rc) - (pr - rr))
    loss = softplus(-m) + alpha * (-pc)          # DPO plus the chosen run's NLL (against likelihood displacement)

Its gradient is w_c * d pc + w_r * d pr with

    w_c = -(beta * sigmoid(-m) + alpha),   w_r = beta * sigmoid(-m)

and pc, pr are sums over sequences, so the gradient can be taken one sequence at a time: pass 1 scores both runs
without gradients (the weights), pass 2 runs each sequence forward and backward alone with its weight. Peak memory
is then that of one sequence, as in SFT. ``pair_backward`` does this; the test compares it with autograd's
gradient of the joint loss.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence


def n_trained(seq: dict) -> int:
    """Number of positions trained in a sequence: those of ``gpu_train.predict_positions`` (span starts at 1 at
    the earliest, ends at the sequence length at the latest)."""
    n = len(seq['input_ids'])
    got = set()
    for b, e in seq['loss_spans']:
        got.update(range(max(b, 1), min(e, n)))
    return len(got)


def run_tokens(run: Sequence[dict]) -> int:
    return sum(n_trained(s) for s in run)


def pair_terms(pc: float, pr: float, rc: float, rr: float, beta: float, alpha: float) -> dict:
    """Loss, margin and the two sequence weights of a pair, from per-token mean scores (floats)."""
    m = beta * ((pc - rc) - (pr - rr))
    sig = 0.0 if m > 700 else (1.0 if m < -700 else 1.0 / (1.0 + math.exp(m)))   # sigmoid(-m), any m
    softplus = math.log1p(math.exp(-m)) if m > -30 else -m        # softplus(-m)
    return {'margin': m, 'loss': softplus - alpha * pc, 'dpo_loss': softplus, 'nll': -pc,
            'w_c': -(beta * sig + alpha), 'w_r': beta * sig}


def run_score(sum_logp: Callable[[dict], object], run: Sequence[dict]) -> float:
    """Per-token mean log-probability of a run, without gradients (``sum_logp`` returns a 0-dim tensor or a
    float; it is called under the caller's no-grad context)."""
    n = run_tokens(run)
    assert n > 0, 'a run without trained tokens'
    return sum(float(sum_logp(s)) for s in run) / n


def pair_backward(sum_logp: Callable[[dict], object], pair: dict, ref: tuple[float, float], beta: float,
                  alpha: float, scale: float = 1.0, no_grad=None) -> dict:
    """Pass 1 (scores, under ``no_grad``) and pass 2 (each sequence's backward with its weight times ``scale``,
    e.g. 1 / pairs per step). ``sum_logp(seq)`` must return the summed log-probability of the sequence's trained
    tokens as a tensor that carries the gradient when called outside ``no_grad``. Returns ``pair_terms`` plus the
    policy scores."""
    import contextlib
    ctx = no_grad or contextlib.nullcontext
    with ctx():
        pc = run_score(sum_logp, pair['chosen'])
        pr = run_score(sum_logp, pair['rejected'])
    t = pair_terms(pc, pr, ref[0], ref[1], beta, alpha)
    for side, w in (('chosen', t['w_c']), ('rejected', t['w_r'])):
        n = run_tokens(pair[side])
        for s in pair[side]:
            (sum_logp(s) * (w * scale / n)).backward()
    t.update(pc=pc, pr=pr)
    return t

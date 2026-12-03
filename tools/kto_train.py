"""Unpaired preference training (KTO) of a LoRA adapter on whole runs (2026-11-24), on a CUDA machine's trainenv.

    python kto_train.py --data DATA --out OUT --base PATH --served SERVED \\
        [--rank 8 --alpha 16 --modules q_proj,...,down_proj --beta 0.1 --lr 1e-5 --accumulate 16 --epochs 1] \\
        [--z0 token --ratio 1.0 --max-tokens 17000] \\
        [--limit-examples 32 --pilot-longest]      # the pilot: N examples of the shuffled order, then stop
        [--checkpoint-every 4 --resume]
    python kto_train.py --data DATA --out OUT --base CONFIG_DIR --tiny-random --limit-examples 2 \\
        --check-limit 2                           # CPU test of the whole path on a 2-layer random model

DATA: ``kto_data``'s OUT (examples.jsonl: ``task``, ``desirable``, ``run``, ``seqs``; check_pairs.jsonl).
The arithmetic is ``kto_core`` (checked on CPU against autograd by ``tests/test_kto_core.py``): reward =
SUM of log-ratios over the run's trained tokens, z0 detached (``--z0``), KTO's loss with weights from the imbalance
(``--ratio`` = lam_d n_d / (lam_u n_u), KTO's [1, 4/3]), gradients one sequence at a time so the peak memory is SFT's.
Defaults from the published runs that worked (docs/RESEARCH_2026-11-24.md: EntroPO's LoRA r8 a16, all linear, LR
1e-5, batch 16, 1 epoch, beta 0.1; no NLL term, it hurt M-DPO). Not from our d31a/v2 (LR 1e-4, per-token means).

The model is gpu_train's and dpo_train's: the QAT q4_0-unquantized checkpoint in NF4, LoRA on the language model's
projections, gradient checkpointing, the loss only at trained positions, logit soft-capping, the adapter saved in
the form the scorer's vLLM serves. The start is the base (LoRA B = 0), so the reference is the base with the LoRA
off. Reference sums are computed once, saved to OUT/ref_scores.json as they go, reused by a resume.

Logged every step (pass-1 values, i.e. the state before the step's update): mean reward per token of the desirable
(rd) and undesirable (ru) examples, z0 per token, the loss, the share of examples on the right side of z0, the
gradient norm, seconds per example, peak memory. After training, the CHECK on check_pairs.jsonl (repositories never
trained): per-token change of the solved run (dc) and of the failed run (dr) against the reference, share of pairs
with dc > dr: the measure of d31a (13/20) and v2 (10/20).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import time
from pathlib import Path

from gpu_train import repo_of
from gpu_train import (BASE, CONFIG_FIELDS, SERVED, batches, file_sha256, lr_at, predict_positions,
                                 read_checkpoint, sum_ce, write_checkpoint)
from kto_core import MODES, lambdas, run_sum, run_tokens, step_backward

SCOPE = r'.*language_model\.layers\.\d+\.(self_attn|mlp)\.(%s)'
TINY_SCOPE = r'.*layers\.\d+\.(self_attn|mlp)\.(%s)'


def load_examples(path: Path, max_tokens: int, heldout: set[str]) -> tuple[list[dict], dict]:
    rows, why = [], {'too long': 0, 'held-out repository': 0, 'no trained tokens': 0}
    seen = set()
    for i, line in enumerate(path.read_text(encoding='utf-8').splitlines()):
        if not line.strip():
            continue
        e = json.loads(line)
        assert e['run'] not in seen, f'run {e["run"]} twice'
        seen.add(e['run'])
        if repo_of(e['task']) in heldout:
            why['held-out repository'] += 1
            continue
        if any(len(s['input_ids']) > max_tokens for s in e['seqs']):
            why['too long'] += 1
            continue
        if not run_tokens(e['seqs']):
            why['no trained tokens'] += 1
            continue
        e['row'] = i
        rows.append(e)
    return rows, why


def tiny_model(config_dir: str):
    """A 2-layer random Gemma 4 text model with the real vocabulary (the token ids are real): the CPU test."""
    import transformers
    cfg = transformers.AutoConfig.from_pretrained(config_dir)
    text = getattr(cfg, 'text_config', cfg)
    text.num_hidden_layers = 2
    text.layer_types = ['sliding_attention', 'full_attention']
    text.hidden_size, text.intermediate_size = 64, 128
    text.num_attention_heads, text.num_key_value_heads, text.num_global_key_value_heads = 2, 1, 1
    text.head_dim = text.global_head_dim = 32
    text.use_cache = False
    cls = getattr(transformers, 'Gemma4ForCausalLM')
    return cls(text)



def warm_cosine(step: int, steps: int, lr: float, ratio: float) -> float:
    """Linear warmup over ``ratio`` of the steps (at least 1), then cosine to 0 (gpu_train.lr_at with 1/20 -> ratio)."""
    import math
    warm = max(1, round(steps * ratio))
    if step <= warm:
        return lr * step / warm
    return lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--served', default=SERVED)
    ap.add_argument('--heldout-repos', default='', help='refused if present in the examples (they must not be there)')
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--alpha', type=int, default=16)
    ap.add_argument('--modules', default='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj')
    ap.add_argument('--beta', type=float, default=0.1)
    ap.add_argument('--z0', choices=MODES, default='token')
    ap.add_argument('--ratio', type=float, default=1.0, help="lam_d n_d / (lam_u n_u), KTO's [1, 4/3]")
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--warmup-ratio', type=float, default=0.1, help="EntroPO/LLaMAFactory's 0.1 (gpu_train used 1/20)")
    ap.add_argument('--accumulate', type=int, default=16, help='examples per optimizer step')
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--max-tokens', type=int, default=17000)
    ap.add_argument('--limit-examples', type=int, default=0, help='pilot: train on the first N examples only')
    ap.add_argument('--pilot-longest', action='store_true',
                    help='with --limit-examples: the example with the longest sequence is one of the N')
    ap.add_argument('--check-limit', type=int, default=0, help='score only the first N check pairs (tests)')
    ap.add_argument('--no-check', action='store_true', help='skip the check (a speed and memory pilot)')
    ap.add_argument('--checkpoint-every', type=int, default=0)
    ap.add_argument('--load', choices=('nf4', 'bf16'), default='nf4',
                    help='nf4: 4-bit QLoRA (the 31B); bf16: the base unquantised (E4B, 2026-11-30)')
    ap.add_argument('--nll-weight', type=float, default=0.0,
                    help='imitation weight per trained token of desirable runs (KTO pull ~lam_d*beta/4; 0 = off)')
    ap.add_argument('--refs-only', action='store_true', help='stop after the reference sums (a parity check)')
    ap.add_argument('--check-at', default='', help='comma-separated steps for a mid-run check (after the checkpoint)')
    ap.add_argument('--check-stop-below', type=int, default=0, help='stop (exit 3) if a mid-run check wins fewer')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--tiny-random', action='store_true', help='CPU test: a 2-layer random model, no quantization')
    args = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file, save_file

    started = time.time()
    out = Path(args.out)
    check_at = {int(s) for s in args.check_at.split(',') if s.strip()}
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data) / 'examples.jsonl'
    held = {r for r in args.heldout_repos.split(',') if r}
    examples, dropped = load_examples(data, args.max_tokens, held)
    assert not dropped['held-out repository'], f'examples from held-out repositories in {data}: {dropped}'
    check = []
    cp = Path(args.data) / 'check_pairs.jsonl'
    if cp.exists() and not args.no_check:
        check = [json.loads(x) for x in cp.read_text(encoding='utf-8').splitlines() if x.strip()]
        if args.check_limit:
            check = check[:args.check_limit]
        check_repos = {repo_of(p['task']) for p in check}
        assert not any(repo_of(e['task']) in check_repos for e in examples), 'a check repository is trained'
    rng = random.Random(args.seed)
    if args.limit_examples:
        order = examples[:]
        random.Random(args.seed + 1).shuffle(order)
        pick = order[:args.limit_examples]
        if args.limit_examples >= 2 and not ({e['desirable'] for e in pick} >= {True, False}):
            other = next(e for e in order[args.limit_examples:] if e['desirable'] != pick[0]['desirable'])
            pick[-1] = other            # a pilot needs both kinds
        if args.pilot_longest:          # the pilot measures the peak memory of the longest sequence in the set
            longest = max(examples, key=lambda e: max(len(s['input_ids']) for s in e['seqs']))
            if not any(e is longest for e in pick):
                pick[-1 if pick[-1]['desirable'] == longest['desirable'] else 0] = longest
            print(f'pilot: longest example {longest["task"]} '
                  f'({max(len(s["input_ids"]) for s in longest["seqs"]):,} tokens)', flush=True)
        examples = sorted(pick, key=lambda e: e['row'])
    assert examples, 'no examples'
    n_d = sum(e['desirable'] for e in examples)
    n_u = len(examples) - n_d
    lam_d, lam_u = lambdas(n_d, n_u, args.ratio)
    steps = max(1, int(len(examples) * args.epochs / args.accumulate))
    module_names = [m for m in args.modules.split(',') if m]
    tokens = sum(len(s['input_ids']) for e in examples for s in e['seqs'])
    trained = sum(run_tokens(e['seqs']) for e in examples)
    print(f'{len(examples)} examples ({n_d} desirable, {n_u} undesirable; {tokens:,} tokens, {trained:,} trained; '
          f'dropped {dropped}); {steps} steps of {args.accumulate}; beta {args.beta}, z0 {args.z0}, lam_d '
          f'{lam_d:.3f}, lam_u {lam_u:.3f}, lr {args.lr}; check {len(check)} pairs', flush=True)
    fingerprint = {'examples_sha256': file_sha256(data), 'examples': len(examples), 'steps': steps,
                   'accumulate': args.accumulate, 'lr': args.lr, 'warmup_ratio': args.warmup_ratio, 'rank': args.rank, 'alpha': args.alpha,
                   'modules': module_names, 'seed': args.seed, 'max_tokens': args.max_tokens, 'epochs': args.epochs,
                   'base': args.base, 'served': args.served, 'beta': args.beta, 'z0': args.z0, 'ratio': args.ratio,
                   'limit_examples': args.limit_examples, 'pilot_longest': args.pilot_longest,
                   'check': sorted(p['task'] for p in check), 'tiny': args.tiny_random}
    if args.nll_weight:     # only when set, so runs without it (kto1a) keep their fingerprint
        fingerprint['nll_weight'] = args.nll_weight
    if args.load != 'nf4':      # only when set, so the 31B runs keep their fingerprint
        fingerprint['load'] = args.load
    ck_path = out / 'resume.pt'
    ck = None
    if args.resume:
        rep = out / 'training_report.json'
        if rep.exists() and json.loads(rep.read_text(encoding='utf-8')).get('done'):
            raise SystemExit(f'resume: {out} holds a finished run; not training')
        ck, ck_file = read_checkpoint(ck_path)
        def same(k, a, b):      # the base by its last two parts (snapshots/REVISION): another machine's path (2026-11-28)
            if k == 'base' and isinstance(a, str) and isinstance(b, str):
                return Path(a).parts[-2:] == Path(b).parts[-2:]
            return a == b
        if ck is not None and not all(same(k, ck['fingerprint'].get(k), v) for k, v in fingerprint.items()):
            diff = {k: (ck['fingerprint'].get(k), v) for k, v in fingerprint.items()
                    if not same(k, ck['fingerprint'].get(k), v)}
            raise SystemExit(f'resume: {ck_file} is from another run (differs in {diff}); not training')
    prior_s = ck['elapsed_s'] if ck else 0.0
    resumes = (ck['resumes'] + [ck['step']]) if ck else []

    cuda = not args.tiny_random
    if cuda:
        import transformers
        from transformers import BitsAndBytesConfig
        cls = getattr(transformers, 'Gemma4ForConditionalGeneration', None) or transformers.AutoModelForImageTextToText
        dtype = torch.bfloat16
        quant = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=dtype)
                 if args.load == 'nf4' else None)
        model = cls.from_pretrained(args.base, quantization_config=quant, device_map={'': 0}, dtype=dtype)
        scope = SCOPE % '|'.join(module_names)
    else:
        # the CPU box's Kaggle-image container has torchao 0.10 beside peft 0.19, which peft refuses; the Modal
        # training image has no torchao. Test only: tell peft's dispatcher there is none.
        import peft.tuners.lora.torchao as peft_torchao
        peft_torchao.is_torchao_available = lambda: False
        torch.manual_seed(args.seed)
        dtype = torch.float32
        model = tiny_model(args.base)
        scope = TINY_SCOPE % '|'.join(module_names)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias='none',
                                             target_modules=scope, task_type='CAUSAL_LM'))
    model.print_trainable_parameters()
    core = model.get_base_model()
    first = next(core.parameters()).device
    cap = getattr(getattr(core.config, 'text_config', core.config), 'final_logit_softcapping', None)
    autocast = (lambda: torch.autocast('cuda', dtype=dtype)) if cuda else contextlib.nullcontext

    def sum_logp(row):
        positions, wanted = predict_positions(row)
        ids = torch.tensor([row['input_ids']], device=first)
        with autocast():
            hidden = core.model(input_ids=ids).last_hidden_state[0]
            return -sum_ce(core, hidden, positions, wanted, cap)

    # reference sums: the base (LoRA off), once, saved as they go; check pairs keyed by task + side
    ref_file = out / 'ref_scores.json'
    refs: dict[str, float] = {}
    if ref_file.exists():
        saved = json.loads(ref_file.read_text(encoding='utf-8'))
        if saved.get('examples_sha256') == fingerprint['examples_sha256']:
            refs = saved['scores']
    jobs = [(e['run'], e['seqs']) for e in examples]
    jobs += [(f'check::{p["task"]}::{side}', p[side]) for p in check for side in ('chosen', 'rejected')]
    todo = [(k, s) for k, s in jobs if k not in refs]
    if todo:
        assert not ck, 'resume: a checkpoint without all its reference scores'
        t = time.time()
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            for k, (key, seqs) in enumerate(todo, 1):
                refs[key] = run_sum(sum_logp, seqs)
                if k % 10 == 0 or k == len(todo):
                    ref_file.write_text(json.dumps({'examples_sha256': fingerprint['examples_sha256'],
                                                    'scores': refs}), encoding='utf-8')
                    print(f'reference sums {len(refs)}/{len(jobs)} ({(time.time() - t) / k:.0f} s a run)', flush=True)
    print(f'reference ready ({time.time() - started:.0f} s since start)', flush=True)
    if args.refs_only:          # the parity check of another GPU's reference sums (lab/train/ref_parity.py), 2026-11-28
        print('REFS_ONLY_DONE', flush=True)
        return 0

    def save(done_steps, done, **extra):
        target = out / 'adapter'
        model.save_pretrained(str(target))
        weights = {k: v.to(torch.bfloat16) for k, v in load_file(str(target / 'adapter_model.safetensors')).items()}
        save_file(weights, str(target / 'adapter_model.safetensors'))
        cfg = json.loads((target / 'adapter_config.json').read_text(encoding='utf-8'))
        cfg.update(base_model_name_or_path=args.served, target_modules=module_names, layers_to_transform=None,
                   inference_mode=True)
        cfg = {k: cfg.get(k, v) for k, v in CONFIG_FIELDS.items()}
        cfg['base_model_name_or_path'] = args.served
        (target / 'adapter_config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
        report = {'kind': 'kto', 'data': args.data, 'base': args.base, 'served': args.served, 'rank': args.rank,
                  'alpha': args.alpha, 'modules': module_names, 'beta': args.beta, 'z0': args.z0,
                  'lambda_d': lam_d, 'lambda_u': lam_u, 'lr': args.lr, 'steps': steps, 'steps_done': done_steps,
                  'done': done, 'accumulate': args.accumulate, 'examples': len(examples), 'desirable': n_d,
                  'undesirable': n_u, 'limit_examples': args.limit_examples, 'tensors': len(weights),
                  'minutes': round((prior_s + time.time() - started) / 60, 1), 'resumed_from_steps': resumes,
                  'tiny': args.tiny_random, **extra}
        (out / 'training_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        return report

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    row_no = {id(e): i for i, e in enumerate(examples)}
    draw = batches(examples, rng, args.accumulate)
    start, last_batch, history, batch = 0, [], [], []
    if ck:
        named = {n: p for n, p in model.named_parameters() if p.requires_grad}
        assert set(named) == set(ck['lora']), 'resume: the checkpoint\'s LoRA weights are not this model\'s'
        with torch.no_grad():
            for n, p in named.items():
                p.copy_(ck['lora'][n].to(device=p.device, dtype=p.dtype))
        opt.load_state_dict(ck['opt'])
        start, history = ck['step'], ck['history']
        for _ in range(start):
            last_batch = [row_no[id(e)] for e in next(draw)]
        assert last_batch == ck['last_batch'], 'resume: the replayed batch order differs from the checkpoint\'s'
        print(f'resumed from step {start} of {steps}; the replayed last batch matches', flush=True)
        del ck
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    def run_check():
        """The held-out check: does the adapter raise the solved run against the failed one on repositories it never
        trained on? Per-token changes, as d31a's and v2's checks (before training every change is 0; 0.5 = chance)."""
        rows = []
        model.eval()
        with torch.no_grad():
            for p in check:
                ch = run_sum(sum_logp, p['chosen']) - refs[f'check::{p["task"]}::chosen']
                rj = run_sum(sum_logp, p['rejected']) - refs[f'check::{p["task"]}::rejected']
                nc, nr = run_tokens(p['chosen']), run_tokens(p['rejected'])
                rows.append({'task': p['task'], 'dc': ch / nc, 'dr': rj / nr, 'dc_sum': ch, 'dr_sum': rj})
        n = len(rows)
        rep = {'pairs': n, 'acc': sum(r['dc'] > r['dr'] for r in rows) / n,
               'wins': sum(r['dc'] > r['dr'] for r in rows),
               'dc': sum(r['dc'] for r in rows) / n, 'dr': sum(r['dr'] for r in rows) / n,
               'gap': sum(r['dc'] - r['dr'] for r in rows) / n,
               'dc_up': sum(r['dc'] > 0 for r in rows), 'dr_down': sum(r['dr'] < 0 for r in rows), 'rows': rows}
        print(f'CHECK on {n} held-out pairs: {rep["wins"]}/{n} dc > dr, gap {rep["gap"]:+.6f}, '
              f'dc {rep["dc"]:+.6f} (up in {rep["dc_up"]}), dr {rep["dr"]:+.6f} '
              f'(down in {rep["dr_down"]}) per token', flush=True)
        return rep

    def per_token(terms, desirable):
        sel = [t for t in terms if t['desirable'] == desirable]
        return (sum(t['r'] for t in sel) / sum(t['n'] for t in sel)) if sel else float('nan')

    for step in range(start + 1, steps + 1):
        t = time.time()
        batch = next(draw)
        last_batch = [row_no[id(e)] for e in batch]
        terms = step_backward(sum_logp, batch, [refs[e['run']] for e in batch], args.beta, lam_d, lam_u, args.z0,
                              no_grad=torch.no_grad, nll_weight=args.nll_weight)
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        for g in opt.param_groups:
            g['lr'] = warm_cosine(step, steps, args.lr, args.warmup_ratio)
        opt.step()
        opt.zero_grad(set_to_none=True)
        right = sum((x['r'] > x['z0']) if x['desirable'] else (x['r'] < x['z0']) for x in terms)
        mean = {'loss': sum(x['loss'] for x in terms) / len(terms), 'rd_tok': per_token(terms, True),
                'ru_tok': per_token(terms, False), 'z0_tok': sum(x['z0'] for x in terms) / sum(x['n'] for x in terms),
                'right': right / len(terms), 'n_d': sum(x['desirable'] for x in terms), 'step': step,
                'grad_norm': norm, 's_per_example': (time.time() - t) / len(batch),
                'peak_gib': (torch.cuda.max_memory_allocated() / 2**30) if cuda else 0.0}
        history.append(mean)
        print(f'step {step}/{steps} loss {mean["loss"]:.4f} rd {mean["rd_tok"]:+.6f} ru {mean["ru_tok"]:+.6f} '
              f'z0 {mean["z0_tok"]:+.6f} right {mean["right"]:.2f} ({mean["n_d"]} d) grad {norm:.3f} '
              f'{mean["s_per_example"]:.0f} s/example peak {mean["peak_gib"]:.1f} GiB '
              f'~{mean["s_per_example"] * len(batch) * (steps - step) / 60:.0f} min left', flush=True)
        if args.checkpoint_every and step % args.checkpoint_every == 0 and step < steps:
            secs = write_checkpoint(ck_path, {
                'step': step, 'fingerprint': fingerprint, 'last_batch': last_batch, 'history': history,
                'resumes': resumes, 'elapsed_s': prior_s + time.time() - started,
                'lora': {n: p.detach().to('cpu', copy=True) for n, p in model.named_parameters() if p.requires_grad},
                'opt': opt.state_dict()})
            print(f'checkpoint at step {step} in {secs:.1f} s', flush=True)
        if check and step in check_at and step < steps:     # a mid-run check, after the checkpoint (2026-11-28)
            print(f'mid-run check at step {step}', flush=True)
            mid = run_check()
            (out / f'check_step{step}.json').write_text(json.dumps(mid, indent=2), encoding='utf-8')
            model.train()
            if mid['wins'] < args.check_stop_below:
                print(f'KTO_STOPPED_BY_CHECK at step {step}: {mid["wins"]}/{mid["pairs"]} < '
                      f'{args.check_stop_below}', flush=True)
                return 3
    model.eval()
    with torch.no_grad():       # the state after the last step, on the last batch's examples (no update)
        final = [(e['desirable'], (run_sum(sum_logp, e['seqs']) - refs[e['run']]) / run_tokens(e['seqs']))
                 for e in batch]
    fd = [x for d, x in final if d]
    fu = [x for d, x in final if not d]
    print(f'after training, last batch: rd {sum(fd) / max(1, len(fd)):+.6f} ru {sum(fu) / max(1, len(fu)):+.6f} '
          f'per token', flush=True)
    check_report = run_check() if check else None
    print(json.dumps(save(steps, True, history=history, check=check_report), indent=2)[:3000])
    for p in (ck_path, ck_path.with_name(ck_path.stem + '_prev' + ck_path.suffix)):
        p.unlink(missing_ok=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

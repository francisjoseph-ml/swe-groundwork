"""Whole-trajectory preference training of a LoRA adapter (RFT_PLAN 10, 2026-11-22), on the GPU box's trainenv.

    python dpo_train.py --data DATA --out OUT --base PATH --served SERVED \\
        --modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj --rank 16 --alpha 16 \\
        [--beta 0.1 --nll 1.0 --lr 1e-4 --accumulate 8 --epochs 1 --max-tokens 17000] \\
        [--limit-pairs 10]      # the pilot: the first N pairs of the shuffled order, then stop
        [--checkpoint-every 2 --resume]

DATA/pairs.jsonl: one row per task, ``{task, chosen: [seq, ...], rejected: [seq, ...]}``, each seq in
``native_data``'s form (``input_ids``, ``loss_spans``, ``labels``); chosen = a solved run, rejected = a failed run of
the same task (the builder decides which). The arithmetic is ``dpo_core`` (checked on CPU against
autograd by ``tests/test_dpo_core.py``): per-token mean log-probability per run, DPO with beta plus ``--nll`` times
the chosen run's NLL, gradients one sequence at a time so the peak memory is SFT's.

The model is gpu_train's: the QAT q4_0-unquantized checkpoint in NF4, LoRA on the language model's projections,
gradient checkpointing, the loss only at trained positions, logit soft-capping, the adapter saved in the form the
scorer's vLLM serves. The start is the base (LoRA B = 0), so the reference is the base: the LoRA switched off
(peft ``disable_adapter``). Reference scores are computed once before training, saved to OUT/ref_scores.json as
they go (a reclaim loses at most a few pairs) and reused by a resume.

Logged every step, averaged over its pairs: the chosen run's change against the reference (dc = pc - rc, must not
fall: if it does the run is stopped and --nll raised, RFT_PLAN 10 check 2), the rejected run's (dr), the margin,
the share of pairs with a positive margin, the loss, seconds per pair and the peak memory.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from dpo_core import pair_backward, run_score, run_tokens
from gpu_train import (BASE, CONFIG_FIELDS, SERVED, batches, file_sha256, lr_at, predict_positions,
                                 read_checkpoint, repo_of, sum_ce, write_checkpoint)


def load_pairs(path: Path, max_tokens: int, heldout: set[str]) -> tuple[list[dict], dict]:
    pairs, why = [], {'too long': 0, 'held-out repository': 0, 'no trained tokens': 0}
    seen = set()
    for i, line in enumerate(path.read_text(encoding='utf-8').splitlines()):
        if not line.strip():
            continue
        p = json.loads(line)
        assert p['task'] not in seen, f'two pairs for task {p["task"]}'
        seen.add(p['task'])
        if repo_of(p['task']) in heldout:
            why['held-out repository'] += 1
            continue
        seqs = p['chosen'] + p['rejected']
        if any(len(s['input_ids']) > max_tokens for s in seqs):
            why['too long'] += 1
            continue
        if not run_tokens(p['chosen']) or not run_tokens(p['rejected']):
            why['no trained tokens'] += 1
            continue
        p['row'] = i
        pairs.append(p)
    return pairs, why


def split_check(pairs: list[dict], min_pairs: int, seed: int, max_per_repo: int = 3) -> tuple[list[dict], list[dict]]:
    """Held-out check pairs (2026-11-22): whole repositories with at most ``max_per_repo`` pairs, drawn in a seeded
    order until ``min_pairs`` pairs are held. No pair of a check repository is trained, so the check asks whether
    the preference carries to unseen repositories (the private board's case). Returns (train, check)."""
    if min_pairs <= 0:
        return pairs, []
    by_repo: dict[str, list[dict]] = {}
    for p in pairs:
        by_repo.setdefault(repo_of(p['task']), []).append(p)
    small = sorted(r for r, ps in by_repo.items() if len(ps) <= max_per_repo)
    random.Random(seed).shuffle(small)
    chosen: set[str] = set()
    held = 0
    for r in small:
        if held >= min_pairs:
            break
        chosen.add(r)
        held += len(by_repo[r])
    assert held >= min_pairs, f'only {held} pairs in repositories of <= {max_per_repo} pairs; want {min_pairs}'
    train = [p for p in pairs if repo_of(p['task']) not in chosen]
    check = [p for p in pairs if repo_of(p['task']) in chosen]
    return train, check


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--served', default=SERVED)
    ap.add_argument('--heldout-repos', default='', help='refused if present in the pairs (they must not be there)')
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--alpha', type=int, default=16)
    ap.add_argument('--modules', default='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj')
    ap.add_argument('--beta', type=float, default=0.1)
    ap.add_argument('--nll', type=float, default=1.0, help='weight of the chosen run\'s NLL (alpha in RFT_PLAN 10)')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--accumulate', type=int, default=8, help='pairs per optimizer step')
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--max-tokens', type=int, default=17000)
    ap.add_argument('--limit-pairs', type=int, default=0, help='pilot: train on the first N pairs only')
    ap.add_argument('--pilot-longest', action='store_true',
                    help='with --limit-pairs: the pair with the longest sequence is one of the N')
    ap.add_argument('--load', choices=('nf4', 'bf16'), default='nf4',
                    help='nf4: 4-bit QLoRA (the 31B); bf16: the base unquantised (E4B, 2026-11-30)')
    ap.add_argument('--checkpoint-every', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--check-pairs', type=int, default=0,
                    help='hold out whole small repositories until this many pairs; scored after training')
    ap.add_argument('--check-tasks', default='',
                    help='file of task ids: these pairs are the check (instead of --check-pairs), and no pair of '
                         'their repositories is trained (2026-11-23: v2 on d31z checked on d31a\'s 20)')
    args = ap.parse_args(argv)

    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file, save_file
    from transformers import BitsAndBytesConfig

    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data) / 'pairs.jsonl'
    held = {r for r in args.heldout_repos.split(',') if r}
    pairs, dropped = load_pairs(data, args.max_tokens, held)
    assert not dropped['held-out repository'], f'pairs from held-out repositories in {data}: {dropped}'
    rng = random.Random(args.seed)
    if args.check_tasks:
        assert not args.check_pairs, '--check-tasks and --check-pairs together'
        want = set(Path(args.check_tasks).read_text(encoding='utf-8').split())
        check = [p for p in pairs if p['task'] in want]
        assert len(check) == len(want), f'check tasks missing from the pairs: {sorted(want - {p["task"] for p in check})}'
        repos = {repo_of(p['task']) for p in check}
        extra = [p['task'] for p in pairs if repo_of(p['task']) in repos and p['task'] not in want]
        pairs = [p for p in pairs if repo_of(p['task']) not in repos]
        print(f'check tasks: {len(check)} pairs from {args.check_tasks}; {len(extra)} other pairs of their '
              f'repositories not trained: {extra}', flush=True)
    else:
        pairs, check = split_check(pairs, args.check_pairs, args.seed + 2)
    if check:
        print(f'check: {len(check)} pairs of {len({repo_of(p["task"]) for p in check})} repositories held out',
              flush=True)
    if args.limit_pairs:
        order = pairs[:]
        random.Random(args.seed + 1).shuffle(order)
        pick = order[:args.limit_pairs]
        if args.pilot_longest:      # the pilot measures the peak memory of the longest sequence in the set
            longest = max(pairs, key=lambda p: max(len(s['input_ids']) for s in p['chosen'] + p['rejected']))
            if not any(p is longest for p in pick):
                pick[-1] = longest
            print(f'pilot: longest pair {longest["task"]} '
                  f'({max(len(s["input_ids"]) for s in longest["chosen"] + longest["rejected"]):,} tokens)', flush=True)
        pairs = sorted(pick, key=lambda p: p['row'])
    assert pairs, 'no pairs'
    steps = max(1, int(len(pairs) * args.epochs / args.accumulate))
    module_names = [m for m in args.modules.split(',') if m]
    tokens = sum(len(s['input_ids']) for p in pairs for s in p['chosen'] + p['rejected'])
    print(f'{len(pairs)} pairs ({tokens:,} tokens; dropped {dropped}); {steps} steps of {args.accumulate} pairs; '
          f'beta {args.beta}, nll {args.nll}, lr {args.lr}', flush=True)
    fingerprint = {'pairs_sha256': file_sha256(data), 'pairs': len(pairs), 'steps': steps,
                   'accumulate': args.accumulate, 'lr': args.lr, 'rank': args.rank, 'alpha': args.alpha,
                   'modules': module_names, 'seed': args.seed, 'max_tokens': args.max_tokens, 'epochs': args.epochs,
                   'base': args.base, 'served': args.served, 'beta': args.beta, 'nll': args.nll,
                   'limit_pairs': args.limit_pairs, 'pilot_longest': args.pilot_longest,
                   'check': sorted(p['task'] for p in check)}
    if args.load != 'nf4':      # only when set, so the 31B runs keep their fingerprint
        fingerprint['load'] = args.load
    ck_path = out / 'resume.pt'
    ck = None
    if args.resume:
        rep = out / 'training_report.json'
        if rep.exists() and json.loads(rep.read_text(encoding='utf-8')).get('done'):
            raise SystemExit(f'resume: {out} holds a finished run; not training')
        ck, ck_file = read_checkpoint(ck_path)
        if ck is not None and ck.get('fingerprint') != fingerprint:
            diff = {k: (ck['fingerprint'].get(k), v) for k, v in fingerprint.items() if ck['fingerprint'].get(k) != v}
            raise SystemExit(f'resume: {ck_file} is from another run (differs in {diff}); not training')
    prior_s = ck['elapsed_s'] if ck else 0.0
    resumes = (ck['resumes'] + [ck['step']]) if ck else []

    cls = getattr(transformers, 'Gemma4ForConditionalGeneration', None) or transformers.AutoModelForImageTextToText
    dtype = torch.bfloat16
    quant = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=dtype)
             if args.load == 'nf4' else None)
    model = cls.from_pretrained(args.base, quantization_config=quant, device_map={'': 0}, dtype=dtype)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    scope = r'.*language_model\.layers\.\d+\.(self_attn|mlp)\.(%s)' % '|'.join(module_names)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias='none',
                                             target_modules=scope, task_type='CAUSAL_LM'))
    model.print_trainable_parameters()
    core = model.get_base_model()
    first = next(core.parameters()).device
    cap = getattr(getattr(core.config, 'text_config', core.config), 'final_logit_softcapping', None)

    def sum_logp(row):
        positions, wanted = predict_positions(row)
        ids = torch.tensor([row['input_ids']], device=first)
        with torch.autocast('cuda', dtype=dtype):
            hidden = core.model(input_ids=ids).last_hidden_state[0]
            return -sum_ce(core, hidden, positions, wanted, cap)

    # reference scores: the base (LoRA off), once, saved as they go
    ref_file = out / 'ref_scores.json'
    refs = {}
    if ref_file.exists():
        saved = json.loads(ref_file.read_text(encoding='utf-8'))
        if saved.get('pairs_sha256') == fingerprint['pairs_sha256']:
            refs = saved['scores']
    todo = [p for p in pairs + check if p['task'] not in refs]
    if todo:
        assert not ck, 'resume: a checkpoint without all its reference scores'
        t = time.time()
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            for k, p in enumerate(todo, 1):
                refs[p['task']] = [run_score(sum_logp, p['chosen']), run_score(sum_logp, p['rejected'])]
                if k % 5 == 0 or k == len(todo):
                    ref_file.write_text(json.dumps({'pairs_sha256': fingerprint['pairs_sha256'], 'scores': refs}),
                                        encoding='utf-8')
                    print(f'reference scores {len(refs)}/{len(pairs) + len(check)} '
                          f'({(time.time() - t) / k:.0f} s a pair)',
                          flush=True)
    print(f'reference ready ({time.time() - started:.0f} s since start)', flush=True)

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
        report = {'kind': 'dpo', 'data': args.data, 'base': args.base, 'served': args.served, 'rank': args.rank,
                  'alpha': args.alpha, 'modules': module_names, 'beta': args.beta, 'nll': args.nll, 'lr': args.lr,
                  'steps': steps, 'steps_done': done_steps, 'done': done, 'accumulate': args.accumulate,
                  'pairs': len(pairs), 'limit_pairs': args.limit_pairs, 'tensors': len(weights),
                  'minutes': round((prior_s + time.time() - started) / 60, 1), 'resumed_from_steps': resumes,
                  **extra}
        (out / 'training_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        return report

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    row_no = {id(p): i for i, p in enumerate(pairs)}
    draw = batches(pairs, rng, args.accumulate)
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
            last_batch = [row_no[id(p)] for p in next(draw)]
        assert last_batch == ck['last_batch'], 'resume: the replayed batch order differs from the checkpoint\'s'
        print(f'resumed from step {start} of {steps}; the replayed last batch matches', flush=True)
        del ck
    torch.cuda.reset_peak_memory_stats()
    for step in range(start + 1, steps + 1):
        t = time.time()
        batch = next(draw)
        last_batch = [row_no[id(p)] for p in batch]
        terms = []
        for p in batch:
            rc, rr = refs[p['task']]
            r = pair_backward(sum_logp, p, (rc, rr), args.beta, args.nll, scale=1 / len(batch),
                              no_grad=torch.no_grad)
            terms.append({'dc': r['pc'] - rc, 'dr': r['pr'] - rr, 'margin': r['margin'], 'loss': r['loss']})
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        for g in opt.param_groups:
            g['lr'] = lr_at(step, steps, args.lr)
        opt.step()
        opt.zero_grad(set_to_none=True)
        mean = {k: sum(x[k] for x in terms) / len(terms) for k in terms[0]}
        mean.update(step=step, acc=sum(x['margin'] > 0 for x in terms) / len(terms), grad_norm=norm,
                    s_per_pair=(time.time() - t) / len(batch),
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        history.append(mean)
        # dc/dr/margin are measured in pass 1, before this step's update: they show the state after step - 1
        print(f'step {step}/{steps} loss {mean["loss"]:.4f} dc {mean["dc"]:+.5f} dr {mean["dr"]:+.5f} margin '
              f'{mean["margin"]:+.5f} acc {mean["acc"]:.2f} grad {norm:.3f} {mean["s_per_pair"]:.0f} s/pair peak '
              f'{mean["peak_gib"]:.1f} GiB ~{mean["s_per_pair"] * len(batch) * (steps - step) / 60:.0f} min left',
              flush=True)
        if args.checkpoint_every and step % args.checkpoint_every == 0 and step < steps:
            secs = write_checkpoint(ck_path, {
                'step': step, 'fingerprint': fingerprint, 'last_batch': last_batch, 'history': history,
                'resumes': resumes, 'elapsed_s': prior_s + time.time() - started,
                'lora': {n: p.detach().to('cpu', copy=True) for n, p in model.named_parameters() if p.requires_grad},
                'opt': opt.state_dict()})
            print(f'checkpoint at step {step} in {secs:.1f} s', flush=True)
    # the state after the last step, on the pairs of the last batch (no update)
    model.eval()
    with torch.no_grad():
        final = []
        for p in batch:
            rc, rr = refs[p['task']]
            final.append((run_score(sum_logp, p['chosen']) - rc, run_score(sum_logp, p['rejected']) - rr))
    if final:
        print(f'after training, last batch: dc {sum(a for a, _ in final) / len(final):+.5f} dr '
              f'{sum(b for _, b in final) / len(final):+.5f}', flush=True)
    # the held-out check: does the adapter prefer the solved run on pairs of repositories it never trained on?
    # Before training every margin is 0 (policy = reference), so the share above 0 is the measure (0.5 = chance).
    check_report = None
    if check:
        rows = []
        with torch.no_grad():
            for p in check:
                rc, rr = refs[p['task']]
                dc = run_score(sum_logp, p['chosen']) - rc
                dr = run_score(sum_logp, p['rejected']) - rr
                rows.append({'task': p['task'], 'dc': dc, 'dr': dr, 'margin': args.beta * (dc - dr)})
        check_report = {'pairs': len(rows), 'acc': sum(r['margin'] > 0 for r in rows) / len(rows),
                        'margin': sum(r['margin'] for r in rows) / len(rows),
                        'dc': sum(r['dc'] for r in rows) / len(rows), 'dr': sum(r['dr'] for r in rows) / len(rows),
                        'rows': rows}
        print(f'CHECK on {len(rows)} held-out pairs: acc {check_report["acc"]:.2f} margin '
              f'{check_report["margin"]:+.5f} dc {check_report["dc"]:+.5f} dr {check_report["dr"]:+.5f}', flush=True)
    print(json.dumps(save(steps, True, history=history, check=check_report), indent=2)[:3000])
    for p in (ck_path, ck_path.with_name(ck_path.stem + '_prev' + ck_path.suffix)):
        p.unlink(missing_ok=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

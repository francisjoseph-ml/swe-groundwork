"""Train a LoRA adapter on sequences from ``native_data``, on any machine with CUDA GPUs (GCP).

    python gpu_train.py --data DATA/native_v1 --out adapters/native_v1 \\
        [--heldout-repos etils,mobly] [--rank 8 --alpha 16 --modules q_proj,v_proj] [--epochs 2] [--lr 1e-4]

The training step is the one that ran on Modal on 2026-10-09 (``modal_train``): the unquantised
QAT checkpoint (``google/gemma-4-31B-it-qat-q4_0-unquantized``) loaded in 4-bit NF4 with bitsandbytes, LoRA on
the language model's attention projections only, gradient checkpointing, the loss computed only at the
positions that predict a trained token (a full-vocabulary projection over 10,000 positions ran an 80 GB GPU
out of memory), AdamW with warm-up then cosine, gradient clipping at 1. The adapter is saved every
``--save-every`` steps and at the end in the form of the organisers' sample adapters: BF16 PEFT keys
``base_model.model.model.language_model.layers.N.self_attn.X.lora_{A,B}.weight`` and
``base_model_name_or_path`` naming the served checkpoint.

What is new: the data are ``sequences.jsonl`` rows ``{input_ids, loss_spans, task}``; held-out loss is
measured on whole repositories left out of training; with several GPUs the model is split across them
(``device_map='auto'``), which lets 4 L4s train when no 80 GB GPU is available.

Resume (2026-11-21, after three spot reclaims in 50 minutes killed e31a at step 10 of 131): with
``--checkpoint-every N`` the run writes ``resume.pt`` every N steps (the LoRA weights in fp32, AdamW's state, the
step, the running loss, the last batch's row numbers, a fingerprint of the data and settings); ``--resume`` continues
from it. The batch order is replayed from the seed and checked against the saved last batch, the learning rate is a
function of the step, and nothing in the step draws random numbers (no dropout), so a resumed run takes the same
steps as an unbroken one. ``resume_check`` tests this on CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

BASE = 'google/gemma-4-31B-it-qat-q4_0-unquantized'
SERVED = 'google/gemma-4-31b-it-qat-w4a16-ct'


def repo_of(task_id: str) -> str:
    return task_id.rsplit('_', 1)[0]


def load_sequences(data_dir: Path, max_tokens: int) -> list[dict]:
    rows = []
    for line in (data_dir / 'sequences.jsonl').read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            if len(row['input_ids']) <= max_tokens and any(e > b for b, e in row['loss_spans']):
                rows.append(row)
    return rows


def split_heldout(rows: list[dict], heldout_repos: set[str]) -> tuple[list[dict], list[dict]]:
    train = [r for r in rows if repo_of(r['task']) not in heldout_repos]
    held = [r for r in rows if repo_of(r['task']) in heldout_repos]
    return train, held


def predict_positions(row: dict) -> tuple[list[int], list[int]]:
    """Positions whose hidden state predicts a trained token, and those tokens (state t predicts token t+1).
    The label is the raw token Gemma wrote: ``labels`` overrides input_ids where the template's rendering of an
    answer differs from the raw completion (review B1; ``native_data``)."""
    ids = row['input_ids']
    labels = row.get('labels') or {}
    trained = set()
    for b, e in row['loss_spans']:
        trained.update(range(max(b, 1), min(e, len(ids))))
    positions = sorted(t - 1 for t in trained)
    return positions, [labels.get(str(t + 1), ids[t + 1]) for t in positions]


CONFIG_FIELDS = {'alpha_pattern': {}, 'auto_mapping': None, 'base_model_name_or_path': SERVED, 'bias': 'none',
                 'fan_in_fan_out': False, 'inference_mode': True, 'init_lora_weights': True, 'layer_replication': None,
                 'layers_pattern': None, 'layers_to_transform': None, 'loftq_config': {}, 'lora_alpha': 16,
                 'lora_dropout': 0.0, 'megatron_config': None, 'megatron_core': 'megatron.core', 'modules_to_save': None,
                 'peft_type': 'LORA', 'r': 8, 'rank_pattern': {}, 'revision': None, 'target_modules': [],
                 'task_type': 'CAUSAL_LM', 'use_dora': False, 'use_rslora': False}
CHUNK_STATE = {'mode': 'chunked', 'fp32': False}   # mode: 'chunked' (training), 'single' (same arithmetic, one
# block), 'sdpa' (PyTorch's own); fp32: compute the blocks in float32 (the check of the chunking logic)


def patch_chunked_attention(chunk: int) -> None:
    """Attention in query chunks for long sequences (2026-11-10).

    Gemma 4's ten full-attention layers have head_dim 512, past what PyTorch's fused SDPA kernels take, so SDPA
    falls back to its math path and holds heads x n x n scores: training ran out of memory on an 80 GB GPU at 14k
    and 18k tokens while 10k worked. Every SDPA call longer than ``chunk`` queries is computed here instead: the
    softmax of each block of ``chunk`` queries against its keys (for sliding-window layers only the keys inside the
    window band), each block recomputed in the backward pass, so memory is heads x chunk x keys. The arithmetic is
    that of the model's own ``eager_attention_forward`` (scores x scaling, mask, float32 softmax, times values);
    ``attention_check`` compares the loss with and without this patch before training.
    """
    import torch
    from torch.utils.checkpoint import checkpoint
    from transformers import AttentionInterface
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    original = ALL_ATTENTION_FUNCTIONS['sdpa']

    def repeat_kv(x, n):
        if n == 1:
            return x
        b, h, s, d = x.shape
        return x[:, :, None, :, :].expand(b, h, n, s, d).reshape(b, h * n, s, d)

    def block(q, k, v, m, scale, q0, k0, window):
        dtype = q.dtype
        if CHUNK_STATE['fp32']:
            q, k, v = q.float(), k.float(), v.float()
            m = m.float() if (m is not None and m.dtype != torch.bool) else m
        w = torch.matmul(q, k.transpose(2, 3)) * scale
        if m is None:
            qi = torch.arange(q0, q0 + q.shape[2], device=q.device)[:, None]
            ki = torch.arange(k0, k0 + k.shape[2], device=q.device)[None, :]
            bad = ki > qi
            if window:
                bad = bad | (ki <= qi - window)
            w = w.masked_fill(bad, float('-inf'))
        elif m.dtype == torch.bool:
            w = w.masked_fill(~m, float('-inf'))
        else:
            w = w + m
        w = torch.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(w, v).to(dtype)

    def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None,
                  **kwargs):
        mode = CHUNK_STATE['mode']
        if mode == 'sdpa' or (mode == 'chunked' and query.shape[2] <= chunk) or key.shape[2] != query.shape[2]:
            return original(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                            sliding_window=sliding_window, **kwargs)
        size = query.shape[2] if mode == 'single' else chunk
        n_rep = query.shape[1] // key.shape[1]
        key, value = repeat_kv(key, n_rep), repeat_kv(value, n_rep)
        scale = scaling if scaling is not None else query.shape[-1] ** -0.5
        window = sliding_window or 0
        n = query.shape[2]
        outs = []
        for q0 in range(0, n, size):
            q1 = min(n, q0 + size)
            k0 = max(0, q0 - window + 1) if window else 0
            q = query[:, :, q0:q1]
            k, v = key[:, :, k0:q1], value[:, :, k0:q1]
            m = attention_mask[:, :, q0:q1, k0:q1] if attention_mask is not None else None
            if torch.is_grad_enabled():
                outs.append(checkpoint(block, q, k, v, m, scale, q0, k0, window, use_reentrant=False))
            else:
                outs.append(block(q, k, v, m, scale, q0, k0, window))
        return torch.cat(outs, dim=2).transpose(1, 2).contiguous(), None

    AttentionInterface.register('sdpa', attention)
    print(f'chunked attention on: blocks of {chunk} queries for sequences longer than that', flush=True)


def lr_at(step: int, steps: int, lr: float) -> float:
    warm = max(1, steps // 20)
    if step <= warm:
        return lr * step / warm
    return lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))


def batches(train_rows: list, rng: random.Random, accumulate: int):
    """The training batches in the order the loop takes them: the rows shuffled by ``rng``, taken from the end,
    shuffled again when used up (the loop's own code before 2026-11-21, moved here so a resume can replay it)."""
    order = []
    while True:
        batch = []
        for _ in range(accumulate):
            if not order:
                order = train_rows[:]
                rng.shuffle(order)
            batch.append(order.pop())
        yield batch


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_checkpoint(path: Path, obj) -> float:
    """Write ``obj`` with torch.save so that a reclaim at any moment leaves a readable checkpoint: a temporary file,
    synced, then the old checkpoint renamed to ``*_prev`` and the new one into place. Returns the seconds taken."""
    import torch
    t = time.time()
    tmp = path.with_name(path.name + '.tmp')
    prev = path.with_name(path.stem + '_prev' + path.suffix)
    with open(tmp, 'wb') as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        os.replace(path, prev)
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return time.time() - t


def read_checkpoint(path: Path):
    """The newest readable checkpoint (``path``, else ``*_prev``) and the file it came from, or (None, None)."""
    import torch
    prev = path.with_name(path.stem + '_prev' + path.suffix)
    for p in (path, prev):
        if p.exists():
            try:
                return torch.load(p, map_location='cpu', weights_only=True), p
            except Exception as e:  # a file cut short by a reclaim: say so and try the older one
                print(f'checkpoint {p} not readable ({type(e).__name__}: {e}); trying the previous one', flush=True)
    return None, None


def sum_ce(core, hidden, positions, wanted, cap, chunk: int = 512):
    """Summed cross-entropy of ``wanted`` at ``positions``, the logits in blocks of ``chunk`` recomputed in the backward
    pass (2026-11-30): 6,700 trained positions x 262,144 tokens in float32 are 6.6 GiB a copy, and a step held several."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def part(h, w):
        logits = core.lm_head(h).float()
        if cap:
            logits = torch.tanh(logits / cap) * cap
        return torch.nn.functional.cross_entropy(logits, w, reduction='sum')

    h = hidden[torch.tensor(positions, device=hidden.device)]
    w = torch.tensor(wanted, device=hidden.device)
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, len(positions), chunk):
        a, b = h[i:i + chunk], w[i:i + chunk]
        total = total + (checkpoint(part, a, b, use_reentrant=False) if torch.is_grad_enabled() else part(a, b))
    return total


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--served', default=SERVED, help='base_model_name_or_path written into the adapter (the scorer\'s '
                    'checkpoint name); E4B: google/gemma-4-e4b-it-qat-w4a16-ct')
    ap.add_argument('--load', choices=('nf4', 'bf16'), default='nf4',
                    help='nf4: 4-bit QLoRA (the 31B); bf16: the base unquantised (a small model fits an 80 GB GPU)')
    ap.add_argument('--heldout-repos', default='')
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--alpha', type=int, default=16)
    ap.add_argument('--modules', default='q_proj,v_proj')
    ap.add_argument('--layers', default='')
    ap.add_argument('--epochs', type=float, default=2.0)
    ap.add_argument('--accumulate', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--max-tokens', type=int, default=17000)
    ap.add_argument('--save-every', type=int, default=20)
    ap.add_argument('--checkpoint-every', type=int, default=0,
                    help='write OUT/resume.pt every N steps (0: never); see the module text')
    ap.add_argument('--resume', action='store_true',
                    help='continue from OUT/resume.pt if it exists (else start at step 0); refuses another run\'s')
    ap.add_argument('--heldout-samples', type=int, default=24)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--compute-dtype', choices=('bf16', 'fp16'), default='bf16')
    # NOT FOR USE YET: on 2026-11-10 the chunked path gave a loss 0.37% off the same arithmetic in one block, in
    # float32 too, so its logic differs somewhere (cause not found); its own check refuses to train.
    ap.add_argument('--chunked-attention', type=int, default=0,
                    help='query block size for attention on long sequences (0: off); see patch_chunked_attention')
    ap.add_argument('--check-only', action='store_true',
                    help='stop after the checks: the chunked-attention check if on, else a memory probe by length')
    args = ap.parse_args(argv)

    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file, save_file
    from transformers import BitsAndBytesConfig

    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_sequences(Path(args.data), args.max_tokens)
    held_repos = {r for r in args.heldout_repos.split(',') if r}
    train_rows, held_rows = split_heldout(rows, held_repos)
    rng = random.Random(args.seed)
    held_rows = rng.sample(held_rows, min(len(held_rows), args.heldout_samples))
    assert train_rows, 'no training sequences'
    steps = max(1, int(len(train_rows) * args.epochs / args.accumulate))
    module_names = [m for m in args.modules.split(',') if m]
    layer_ids = [int(x) for x in args.layers.split(',') if x.strip()] or None
    print(f'{len(train_rows)} train / {len(held_rows)} held-out sequences (held-out repos {sorted(held_repos)}); '
          f'{steps} steps of {args.accumulate}', flush=True)
    ck_path = out / 'resume.pt'
    # everything that decides the steps; a checkpoint of another run (other data or settings) is refused
    fingerprint = {'sequences_sha256': file_sha256(Path(args.data) / 'sequences.jsonl'),
                   'train_sequences': len(train_rows), 'steps': steps, 'accumulate': args.accumulate, 'lr': args.lr,
                   'rank': args.rank, 'alpha': args.alpha, 'modules': module_names, 'layers': layer_ids,
                   'seed': args.seed, 'max_tokens': args.max_tokens, 'epochs': args.epochs, 'base': args.base,
                   'load': args.load, 'served': args.served, 'heldout_repos': sorted(held_repos),
                   'compute_dtype': args.compute_dtype, 'chunked_attention': args.chunked_attention}
    ck = None
    if args.resume and not args.check_only:
        report_file = out / 'training_report.json'
        if report_file.exists() and json.loads(report_file.read_text(encoding='utf-8')).get('done'):
            raise SystemExit(f'resume: {out} holds a finished run (training_report.json done); not training')
        ck, ck_file = read_checkpoint(ck_path)
        if ck is None:
            print('resume: no checkpoint, starting at step 0', flush=True)
        elif ck.get('fingerprint') != fingerprint:
            diff = {k: (ck.get('fingerprint', {}).get(k), v) for k, v in fingerprint.items()
                    if ck.get('fingerprint', {}).get(k) != v}
            raise SystemExit(f'resume: {ck_file} is from another run (differs in {diff}); not training')
    prior_s = ck['elapsed_s'] if ck else 0.0
    resumes = (ck['resumes'] + [ck['step']]) if ck else []
    row_no = {id(r): i for i, r in enumerate(train_rows)}

    if args.chunked_attention:
        patch_chunked_attention(args.chunked_attention)
    cls = getattr(transformers, 'Gemma4ForConditionalGeneration', None) or transformers.AutoModelForImageTextToText
    dtype = torch.float16 if args.compute_dtype == 'fp16' else torch.bfloat16   # T4 has no bf16
    quant = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=dtype)
             if args.load == 'nf4' else None)
    device_map = {'': 0} if torch.cuda.device_count() == 1 else 'auto'
    model = cls.from_pretrained(args.base, quantization_config=quant, device_map=device_map, dtype=dtype)
    model.config.use_cache = False
    # Not peft's prepare_model_for_kbit_training: it casts every unquantised weight to fp32, and Gemma's 262k-token
    # embedding alone then needs 5.25 GB more on the first GPU (out of memory on Kaggle, 2026-11-09). The frozen
    # weights stay in the compute dtype; only the LoRA weights train (peft keeps them fp32).
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    # Language model only (the vision tower has projections of the same names); attention and, since
    # 2026-11-10, the MLP projections (gate_proj, up_proj, down_proj: all-layer LoRA matches full fine-tuning on
    # small data where attention-only falls short, "LoRA Without Regret").
    scope = r'.*language_model\.layers\.%s\.(self_attn|mlp)\.(%s)' % (
        r'\d+' if layer_ids is None else '(%s)' % '|'.join(str(i) for i in layer_ids), '|'.join(module_names))
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias='none',
                                             target_modules=scope, task_type='CAUSAL_LM'))
    model.print_trainable_parameters()
    attached = {m: sum(1 for n, mod in model.named_modules() if n.endswith('.' + m) and hasattr(mod, 'lora_A'))
                for m in module_names}
    print('LoRA modules attached:', attached, flush=True)
    assert all(attached.values()), f'a requested module matched nothing: {attached}'
    core = model.get_base_model()
    first = next(core.parameters()).device
    cap = getattr(getattr(core.config, 'text_config', core.config), 'final_logit_softcapping', None)

    def loss_of(row, reduction='mean'):
        positions, wanted = predict_positions(row)
        ids = torch.tensor([row['input_ids']], device=first)
        with torch.autocast('cuda', dtype=dtype):
            hidden = core.model(input_ids=ids).last_hidden_state[0]
            total = sum_ce(core, hidden, positions, wanted, cap)
        return total / len(wanted) if reduction == 'mean' else total

    def heldout_loss():
        if not held_rows:
            return float('nan')
        model.eval()
        with torch.no_grad():
            vals = [float(loss_of(r)) for r in held_rows]
        model.train()
        return sum(vals) / len(vals)

    def save(done_steps, done, **extra):
        target = out / 'adapter'
        model.save_pretrained(str(target))
        weights = {k: v.to(torch.bfloat16) for k, v in load_file(str(target / 'adapter_model.safetensors')).items()}
        save_file(weights, str(target / 'adapter_model.safetensors'))
        cfg = json.loads((target / 'adapter_config.json').read_text(encoding='utf-8'))
        cfg.update(base_model_name_or_path=args.served, target_modules=module_names, layers_to_transform=layer_ids,
                   inference_mode=True)
        # Only the fields of the adapters the scorer's vLLM 0.19.1 has served (Gate 0, the organisers' samples):
        # newer peft (0.21) writes many more, which that loader was never shown to accept.
        cfg = {k: cfg.get(k, v) for k, v in CONFIG_FIELDS.items()}
        cfg['base_model_name_or_path'] = args.served
        (target / 'adapter_config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
        report = {'data': args.data, 'base': args.base, 'served': args.served, 'load': args.load, 'rank': args.rank, 'alpha': args.alpha,
                  'modules': module_names, 'layers': layer_ids, 'steps': steps, 'steps_done': done_steps,
                  'done': done, 'accumulate': args.accumulate, 'lr': args.lr, 'train_sequences': len(train_rows),
                  'heldout_repos': sorted(held_repos), 'heldout_loss_before': before, 'tensors': len(weights),
                  'first_keys': sorted(weights)[:4], 'minutes': round((prior_s + time.time() - started) / 60, 1),
                  'resumed_from_steps': resumes, **extra}
        (out / 'training_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        return report

    if args.chunked_attention:
        # The same sequence with and without the patch must give the same loss (bf16 arithmetic: close, not equal),
        # and its gradient must flow; a sequence of 2.5 to 3 blocks so several blocks and the window band are used.
        probe = min((r for r in rows if len(r['input_ids']) > 2.5 * args.chunked_attention),
                    key=lambda r: abs(len(r['input_ids']) - 3 * args.chunked_attention), default=None)
        assert probe is not None, 'no sequence long enough to check the chunked attention'
        model.eval()
        with torch.no_grad():
            CHUNK_STATE['mode'] = 'sdpa'
            plain = float(loss_of(probe))
            CHUNK_STATE['mode'] = 'single'
            single = float(loss_of(probe))
            CHUNK_STATE['mode'] = 'chunked'
            chunked = float(loss_of(probe))
            CHUNK_STATE['fp32'] = True          # the logic itself, with bf16 rounding taken out of attention
            CHUNK_STATE['mode'] = 'single'
            single32 = float(loss_of(probe))
            CHUNK_STATE['mode'] = 'chunked'
            chunked32 = float(loss_of(probe))
            CHUNK_STATE['fp32'] = False
        model.train()
        loss = loss_of(probe)
        loss.backward()
        grad = sum(float(p.grad.norm()) for p in model.parameters() if p.requires_grad and p.grad is not None)
        opt_zero = [p for p in model.parameters() if p.requires_grad]
        for p in opt_zero:
            p.grad = None
        rel = abs(single32 - chunked32) / max(1e-6, abs(single32))   # the chunking logic, float32 attention
        rel16 = abs(single - chunked) / max(1e-6, abs(single))           # the same in bf16: rounding only
        rel_sdpa = abs(plain - chunked) / max(1e-6, abs(plain))   # vs PyTorch's kernels: bf16 rounding differs
        print(f'chunked-attention check on {len(probe["input_ids"])} tokens: loss {plain:.5f} SDPA, {single:.5f} '
              f'one block, {chunked:.5f} chunked (bf16: chunked vs one block {rel16:.2e}, vs SDPA {rel_sdpa:.2e}); '
              f'float32 attention: {single32:.6f} one block, {chunked32:.6f} chunked ({rel:.2e}); '
              f'gradient norm {grad:.4f}', flush=True)
        # A wrong mask (future tokens visible, or the window ignored) moves the loss many times over, not by 1%.
        assert rel < 2e-4 and rel_sdpa < 2e-2 and grad > 0 and math.isfinite(grad), \
            'chunked attention does not match: not training'
        if args.check_only:
            # memory on the longest sequence, forward and backward, as a training step would use it
            longest = max(rows, key=lambda r: len(r['input_ids']))
            torch.cuda.reset_peak_memory_stats()
            t1 = time.time()
            loss_of(longest).backward()
            for p in opt_zero:
                p.grad = None
            print(f'longest sequence {len(longest["input_ids"])} tokens: one step {time.time() - t1:.0f} s, peak '
                  f'memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB of '
                  f'{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}', flush=True)
            return 0
    if args.check_only:
        # Memory probe: one training step (forward and backward, train mode) on sequences of rising length, up to
        # the longest under --max-tokens; reports which fit. Out of memory ends the probe, not the process.
        model.train()
        lengths = sorted({len(r['input_ids']) for r in rows})
        # args.max_tokens added 2026-11-14: E4B's cap is 20,000 and the old list stopped at 18,500, so the longest
        # sequence kept would not have been probed
        picks = [max(l for l in lengths if l <= cap)
                 for cap in sorted({8000, 10000, 12000, 14000, 16000, 17000, 18500, args.max_tokens})
                 if cap <= args.max_tokens and any(l <= cap for l in lengths)]
        for n_tok in dict.fromkeys(picks):
            row = next(r for r in rows if len(r['input_ids']) == n_tok)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t1 = time.time()
            try:
                loss_of(row).backward()
                ok = True
            except torch.OutOfMemoryError:
                ok = False
            for p in model.parameters():
                p.grad = None
            print(f'memory probe {n_tok} tokens: {"fits" if ok else "OUT OF MEMORY"}, {time.time() - t1:.0f} s, '
                  f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
            if not ok:
                break
        return 0
    if ck:
        before = ck['before']
        print(f'held-out loss before: {before:.4f} (from the checkpoint; {time.time() - started:.0f} s)', flush=True)
    else:
        before = heldout_loss()
        print(f'held-out loss before: {before:.4f} ({time.time() - started:.0f} s)', flush=True)
    # from_pretrained returns the model in eval mode, and gradient checkpointing only acts in train mode. Without
    # a held-out set nothing switched the mode, so every layer's activations were kept and training ran out of
    # memory at 10k, 14k and 18k tokens (2026-11-10); October's runs had held-out rows, whose loss loop switched it.
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    draw = batches(train_rows, rng, args.accumulate)
    start, running, seen, last_batch = 0, 0.0, 0, []
    if ck:
        named = {n: p for n, p in model.named_parameters() if p.requires_grad}
        assert set(named) == set(ck['lora']), 'resume: the checkpoint\'s LoRA weights are not this model\'s'
        with torch.no_grad():
            for n, p in named.items():
                p.copy_(ck['lora'][n].to(device=p.device, dtype=p.dtype))
        opt.load_state_dict(ck['opt'])
        start, running, seen = ck['step'], ck['running'], ck['seen']
        for _ in range(start):           # the batches already trained, drawn again so the order continues
            last_batch = [row_no[id(r)] for r in next(draw)]
        assert last_batch == ck['last_batch'], 'resume: the replayed batch order differs from the checkpoint\'s'
        print(f'resumed from step {start} of {steps} ({ck_file.name}; earlier resumes at {ck["resumes"]}); the '
              f'replayed last batch matches', flush=True)
        del ck
    t0 = time.time()
    epoch_steps = max(1, len(train_rows) // args.accumulate)
    for step in range(start + 1, steps + 1):
        # The loss is weighted by trained tokens across the accumulated batch (review B4/D15), not averaged per
        # sequence: a short sequence no longer weighs as much as a long one.
        batch = next(draw)
        last_batch = [row_no[id(r)] for r in batch]
        batch_tokens = sum(len(predict_positions(r)[0]) for r in batch)
        for row in batch:
            loss = loss_of(row, reduction='sum') / batch_tokens
            loss.backward()
            running += float(loss) * args.accumulate
            seen += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for g in opt.param_groups:
            g['lr'] = lr_at(step, steps, args.lr)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 5 == 0 or step == steps:
            per = (time.time() - t0) / (step - start)
            print(f'step {step}/{steps} loss {running / seen:.4f} {per:.1f} s/step ~{per * (steps - step) / 60:.0f} min left',
                  flush=True)
            last, running, seen = running / max(1, seen), 0.0, 0
            if step % args.save_every == 0 and step < steps:
                save(step, False, train_loss=last)
        if args.checkpoint_every and step % args.checkpoint_every == 0 and step < steps:
            secs = write_checkpoint(ck_path, {
                'step': step, 'fingerprint': fingerprint, 'running': running, 'seen': seen,
                'last_batch': last_batch, 'before': before, 'resumes': resumes,
                'elapsed_s': prior_s + time.time() - started,
                'lora': {n: p.detach().to('cpu', copy=True) for n, p in model.named_parameters() if p.requires_grad},
                'opt': opt.state_dict()})
            print(f'checkpoint at step {step}: {ck_path.stat().st_size / 2**30:.2f} GiB in {secs:.1f} s', flush=True)
        if args.epochs > 1 and step == epoch_steps and step < steps:
            # keep the end of epoch 1 apart (later saves overwrite `adapter`), to compare epochs if needed
            import shutil
            save(step, False, epoch=1)
            shutil.copytree(out / 'adapter', out / 'adapter_epoch1', dirs_exist_ok=True)
            print(f'epoch 1 adapter kept at step {step}', flush=True)
    after = heldout_loss()
    print(f'held-out loss after: {after:.4f} (before {before:.4f})', flush=True)
    print(json.dumps(save(steps, True, heldout_loss_after=after), indent=2))
    for p in (ck_path, ck_path.with_name(ck_path.stem + '_prev' + ck_path.suffix)):
        p.unlink(missing_ok=True)     # the adapter is saved; a finished run is never resumed (checked above)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

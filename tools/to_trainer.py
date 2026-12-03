"""From build_sequences.py's output to the input files of the trainers in this folder.

    python to_trainer.py sft.jsonl   sft   OUT_DIR     -> OUT_DIR/sequences.jsonl   (gpu_train.py)
    python to_trainer.py pairs.jsonl pairs OUT_DIR     -> OUT_DIR/pairs.jsonl       (dpo_train.py; one pair a task)
    python to_trainer.py kto.jsonl   kto   OUT_DIR     -> OUT_DIR/examples.jsonl    (kto_train.py)
"""
import json
import sys
from pathlib import Path


def spans(mask):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            out.append([i, j])
            i = j
        else:
            i += 1
    return out


def main():
    src, kind, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in open(src, encoding='utf-8')]
    seq = lambda r: {'input_ids': r['input_ids'], 'loss_spans': spans(r['mask'])}  # noqa: E731
    if kind == 'sft':
        name, recs = 'sequences.jsonl', [{**seq(r), 'task': r['task_id'], 'run': r['run_id']} for r in rows]
    elif kind == 'kto':
        runs = {}
        for r in rows:
            x = runs.setdefault(r['run_id'], {'task': r['task_id'], 'desirable': r['label'] == 'good', 'run': r['run_id'], 'seqs': []})
            x['seqs'].append(seq(r))
        name, recs = 'examples.jsonl', list(runs.values())
    else:
        pairs = {}
        for r in rows:
            x = pairs.setdefault(r['pair'], {'task': r['task_id'], 'chosen': [], 'rejected': []})
            x[r['label']].append(seq(r))
            x[r['label'] + '_run'] = r['run_id']
        name, recs, seen = 'pairs.jsonl', [], set()
        for x in pairs.values():
            if x['chosen'] and x['rejected'] and x['task'] not in seen:
                seen.add(x['task'])
                recs.append(x)
    (out / name).write_text(''.join(json.dumps(x) + '\n' for x in recs), encoding='utf-8', newline='\n')
    print(len(recs), 'rows in', out / name)


if __name__ == '__main__':
    main()

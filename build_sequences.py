"""Training sequences from the released runs, with the exact token ids the model wrote.

    python build_sequences.py --data runs31 --tokenizer google/gemma-4-31b-it --task sft --out sft.jsonl
    python build_sequences.py --data runs31 --tokenizer ... --task pairs --out pairs.jsonl
    python build_sequences.py --data runs31 --tokenizer ... --task kto   --out kto.jsonl

``--data`` is a folder with ``runs.parquet`` and ``completion_ids.parquet``. Needs pyarrow, transformers, jinja2.

One sequence per context (a run that was summarised has several). Prompts are rendered with the model's chat template;
every reply is the recorded ``completion_token_ids``, never re-rendered text, because in about 6% of the calls rendering
gives other tokens than the model wrote (argument order, calls repaired by the server's parser). ``mask`` is 1 on the
replies and 0 elsewhere; messages carried over a summary are never trained twice.

The tool descriptions and the task rules of the competition's harness are not in the release (their package states no
licence). By default the tools are declared by name and parameters (``tool_schemas.json``) and the rules stay out. To
rebuild what the model really saw, take both from the public package and pass them:
  --tools tools.json    the declarations as the harness sends them (a JSON list, OpenAI format)
  --rules rules.txt     the task message with <REPO>, <PROBLEM> and <TREE> in the places of those three; its sha256 is
                        ``removed.task_wrapper_sha256``
The script then counts the prompts that are exact: ``calls[].prompt_ids_sha256`` is the sha256 of the prompt's ids joined
with commas, first 16 hex digits. Use the model's own chat template (sha256 94899c0f917d...).

Defaults for ``sft``: solved, plain agent, no scratch file left in the patch, no repeated call, task split ``other``.
``pairs``: a solved and a failed plain run of the same task. Rates over tasks are only valid with ``selection == 'all'``.
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


NOTE = "[harness text removed, see 'removed']"
CLOSE = 101                                           # '<channel|>', the end of a thought


def restore(text, rules, repo):
    """The task message with the harness's words put back."""
    p = text.split(NOTE)
    if not rules or len(p) != 3:
        return text
    return rules.replace('<REPO>', repo).replace('<PROBLEM>', p[1][2:-2]).replace('<TREE>', p[2][2:])


def messages(rows, system, rules=None, repo=''):
    # the server passes the system text as a list of parts; the template then ends it with one space
    out, names = [{'role': 'system', 'content': [{'type': 'text', 'text': system}]}] if system else [], {}
    for m in rows:
        if m.get('not_sent_back'):
            continue
        x = {'role': m['role'], 'content': m['content'] or ''}
        if m['role'] == 'user':
            x['content'] = restore(x['content'], rules, repo)
            head, _, rest = x['content'].partition(':' + chr(10))
            if head == 'For context':                        # the agent framework sends a summary as two parts
                x['content'] = [{'type': 'text', 'text': 'For context:'}, {'type': 'text', 'text': rest}]
        if m['role'] == 'assistant':
            if m['reasoning']:
                x['reasoning'] = x['reasoning_content'] = m['reasoning']
            if m['tool_calls']:
                x['tool_calls'] = []
                for t in m['tool_calls']:
                    names[t['call']] = t['name']
                    try:
                        a = json.loads(t['arguments'])
                    except ValueError:
                        a = t['arguments']
                    x['tool_calls'].append({'id': t['call'], 'type': 'function', 'function': {'name': t['name'], 'arguments': a}})
        elif m['role'] == 'tool':
            x.update(tool_call_id=m['call'], name=names.get(m['call'], 'tool'))
        out.append(x)
    return out


def align(seq, prompt, tok):
    """Where in ``prompt`` the recorded ``seq`` ends, if the two differ only in line breaks at the end of a thought (the
    template writes one more than the model did); None if anything else differs."""
    i = j = 0
    while i < len(seq):
        e = next((k for k in range(i, len(seq)) if seq[k] == CLOSE), None)
        if e is None:
            n = len(seq) - i
            return j + n if prompt[j:j + n] == seq[i:] else None
        f = next((k for k in range(j, len(prompt)) if prompt[k] == CLOSE), None)
        if f is None:
            return None
        if seq[i:e] != prompt[j:f] and tok.decode(seq[i:e]).rstrip() != tok.decode(prompt[j:f]).rstrip():
            return None
        i, j = e + 1, f + 1
    return j


def sequences(run, ids, tok, tools, rules=None, st=None):
    """[(ids, mask)] of one run, one per context; a context whose replies have no ids is left out."""
    out = []
    for j, seg in enumerate(run['segments']):
        calls = [c for c in run['calls'] if c['segment'] == j and c['kind'] == 'agent']
        base = seg.get('system_prompt') or run['system_prompt']
        seq, mask, done = [], [], True
        for c in calls:
            got = ids[c['n']]
            if got is None:
                done = False
                break
            text = tok.apply_chat_template(messages(seg['messages'][:c['message']], base, rules, run['repo']), tools=tools,
                                           tokenize=False, add_generation_prompt=True, enable_thinking=True)
            prompt = tok(text, add_special_tokens=False)['input_ids']
            if st is not None:
                st['prompts'] += 1
                st['prompts exactly as the model saw them'] += \
                    hashlib.sha256(','.join(map(str, prompt)).encode()).hexdigest()[:16] == c['prompt_ids_sha256']
            # what came before in this context stays as recorded; the new part of the prompt starts after it
            k = align(seq, prompt, tok)
            if k is None:                                      # the history reads differently from what was written
                out.append((seq, mask))                        # (repaired or re-ordered arguments): start a new sequence
                seq, mask, k = [], [], 0
            new = prompt[k:]
            seq = seq + new + got
            mask = mask + [0] * len(new) + [1] * len(got)
        if seq and done:
            out.append((seq, mask))
    return out


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--tokenizer', required=True, help='a model name, or a folder with tokenizer.json and a .jinja template')
    ap.add_argument('--task', choices=('sft', 'kto', 'pairs'), required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tools', help='tool declarations (JSON list, OpenAI format); default: names and parameters only')
    ap.add_argument('--rules', help='the task message of the harness with <REPO>, <PROBLEM>, <TREE>')
    ap.add_argument('--splits', nargs='+', default=['other'], help="task splits to use; 'heldout_105' and the E4B sets are evaluation tasks")
    ap.add_argument('--arm', default='plain')
    ap.add_argument('--keep-scratch', action='store_true')
    ap.add_argument('--keep-repeats', action='store_true')
    ap.add_argument('--max-len', type=int, default=32768)
    ap.add_argument('--limit', type=int, default=0, help='stop after this many runs (a quick try)')
    a = ap.parse_args()
    d, p = Path(a.data), Path(a.tokenizer)
    if (p / 'tokenizer.json').exists():
        tok = PreTrainedTokenizerFast(tokenizer_file=str(p / 'tokenizer.json'), bos_token='<bos>', eos_token='<eos>')
        tok.chat_template = sorted(p.glob('*.jinja'))[-1].read_text(encoding='utf-8')
    else:
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    schemas = json.loads((d / 'tool_schemas.json').read_text(encoding='utf-8'))
    rules = Path(a.rules).read_text(encoding='utf-8') if a.rules else None
    given = json.loads(Path(a.tools).read_text(encoding='utf-8')) if a.tools else None
    f = pq.ParquetFile(d / 'runs.parquet')
    meta = f.read(columns=['run_id', 'task_id', 'solved', 'arm', 'task_split', 'scratch_files_in_patch', 'repeated_calls', 'flag_network_used',
                           'flag_test_phase_missing_package', 'outcome', 'completion_tokens']).to_pylist()
    st, use = Counter(), {}
    by_task = defaultdict(lambda: [[], []])
    for r in meta:
        why = ('arm' if r['arm'] != a.arm else 'split' if r['task_split'] not in a.splits else 'network' if r['flag_network_used'] else
               'broken test environment' if r['flag_test_phase_missing_package'] else
               'scratch file left' if r['solved'] and r['scratch_files_in_patch'] and not a.keep_scratch else
               'repeated calls' if r['solved'] and r['repeated_calls'] and not a.keep_repeats else
               'failed run' if a.task == 'sft' and not r['solved'] else None)
        if why:
            st['left out: ' + why] += 1
            continue
        by_task[r['task_id']][r['solved']].append(r)
        use[r['run_id']] = ('good' if r['solved'] else 'bad', None)
    if a.task == 'pairs':
        use = {}
        for t, (bad, good) in by_task.items():
            for n, (b, g) in enumerate(zip(sorted(bad, key=lambda r: r['completion_tokens']), sorted(good, key=lambda r: r['completion_tokens']))):
                use[b['run_id']], use[g['run_id']] = ('rejected', f'{t}#{n}'), ('chosen', f'{t}#{n}')
                st['pairs'] += 1
    with open(a.out, 'w', encoding='utf-8', newline='\n') as w:
        n, idf = 0, pq.ParquetFile(d / 'completion_ids.parquet')
        ids = {}
        for b in idf.iter_batches(500):
            ids.update((x['run_id'], x['completion_token_ids']) for x in b.to_pylist() if x['run_id'] in use)
        for b in f.iter_batches(100, columns=['run_id', 'task_id', 'segments', 'calls', 'system_prompt', 'removed', 'solved', 'repo']):
            for r in b.to_pylist():
                if r['run_id'] not in use or (a.limit and n >= a.limit):
                    continue
                n += 1
                role, pair = use[r['run_id']]
                tools = given or [{'type': 'function', 'function': {'name': t['name'], 'description': t['name'], 'parameters': t['parameters']}}
                                  for t in schemas[json.loads(r['removed'])['tool_descriptions_sha256']]]
                for k, (seq, mask) in enumerate(sequences(r, ids[r['run_id']], tok, tools, rules, st)):
                    if len(seq) > a.max_len:
                        st['sequence longer than --max-len, cut off'] += 1
                        seq, mask = seq[:a.max_len], mask[:a.max_len]
                    if not any(mask):
                        continue
                    st['sequences'] += 1
                    st['tokens'] += len(seq)
                    st['trained tokens'] += sum(mask)
                    st['runs used'] = n
                    w.write(json.dumps({'run_id': r['run_id'], 'task_id': r['task_id'], 'part': k, 'label': role, 'pair': pair,
                                        'input_ids': seq, 'mask': mask}) + '\n')
    for k, v in st.items():
        print(f'{k:45s} {v}')


if __name__ == '__main__':
    main()

"""Checks 1-3 on a set of training sequences: loops, turn starts, remembered fixes. Every one of them exists because an
adapter that had passed all our counts failed on it.

    python check_sequences.py sft.jsonl --tokenizer DIR_OR_MODEL

Input: the output of build_sequences.py (``input_ids``, ``mask``), Gemma 4's chat format.

1. Loops. What made v1 repeat the same searches for minutes: trained calls with a one-line thought (under 25 tokens) or
   none, chains of them, the same call twice, git-history searches, greps with many alternatives.
2. Turn starts. v1b ended every turn at once: its loop filter had left 30 trained answers that open a turn, five of them
   empty. Counted here: how many trained answers open a turn, how many are empty (end of turn within 4 tokens).
3. Remembered fixes. A teacher's thoughts that lean on knowing the repository's history or the grader ("upstream",
   "the gold patch", "hidden tests") teach recall that private code does not have.
"""
import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

RECALL = re.compile(r"\bupstream\b|\bI recall\b|\bI remember\b|\blet me recall\b|\bfrom memory\b|\bsearch memory\b|\bmy memory\b|"
                    r"actual fix|real fix|original fix|the real commit|the actual commit|in the actual repo|\bgold patch\b|"
                    r"\bgrading tests?\b|\bhidden tests?\b", re.I)
GIT = re.compile(r'\bgit\s+(?:log|show|blame|reflog)\b')
CALL = re.compile(r'<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>', re.S)
THOUGHT = re.compile(r'<\|channel>thought\n?(.*?)(?:<channel\|>|$)', re.S)


def load(name):
    p = Path(name)
    if (p / 'tokenizer.json').exists():
        from transformers import PreTrainedTokenizerFast
        return PreTrainedTokenizerFast(tokenizer_file=str(p / 'tokenizer.json'))
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('data')
    ap.add_argument('--tokenizer', required=True)
    a = ap.parse_args()
    tok = load(a.tokenizer)
    n = Counter()
    short, kinds, spans_tokens, thoughts = [], Counter(), 0, []
    last_run, last_call, chain, chains = None, None, 0, Counter()
    for line in open(a.data, encoding='utf-8'):
        r = json.loads(line)
        ids, mask = r['input_ids'], r['mask']
        n['sequences'] += 1
        if r['run_id'] != last_run:
            last_run, last_call, chain = r['run_id'], None, 0
        i = 0
        while i < len(ids):
            if not mask[i]:
                i += 1
                continue
            j = i
            while j < len(ids) and mask[j]:
                j += 1
            text = tok.decode(ids[i:j], skip_special_tokens=False)
            spans_tokens += j - i
            n['trained answers'] += 1
            # 2. turn starts
            if tok.decode(ids[max(0, i - 3):i], skip_special_tokens=False).endswith('<|turn>model\n'):
                n['trained answers that open a turn'] += 1
                if j - i <= 4:
                    n['  of them empty'] += 1
                kinds['call' if '<|tool_call>' in text else 'text'] += 1
            # 1. loops
            t = THOUGHT.search(text)
            k = len(tok(t[1], add_special_tokens=False)['input_ids']) if t else 0
            c = CALL.search(text)
            if c:
                n['trained calls'] += 1
                thoughts.append(k)
                n['  without a thought'] += k == 0
                n['  with a thought under 25 tokens'] += 0 < k < 25
                chain = chain + 1 if k < 25 else 0
                n['chains of 3 or more such calls in a row'] += chain == 3
                n['the same call twice in a row'] += (c[1], c[2]) == last_call
                last_call = (c[1], c[2])
                n['git-history searches'] += bool(GIT.search(c[2]))
                n['greps with 5 or more alternatives'] += c[1] == 'run_command' and 'grep' in c[2] and c[2].count('\\|') + c[2].count('|') >= 5
            # 3. remembered fixes
            if t and RECALL.search(t[1]):
                n['thoughts that recall the fix or the grader'] += 1
                if len(short) < 3:
                    m = RECALL.search(t[1])
                    short.append(t[1][max(0, m.start() - 60):m.end() + 40].replace('\n', ' '))
            i = j
    print(f"{n['sequences']} sequences, {spans_tokens} trained tokens")
    for k, v in n.items():
        if k != 'sequences':
            base = n['trained calls'] if k.startswith('  w') else n['trained answers that open a turn'] if k.startswith('  o') else n['trained answers']
            print(f'  {k:48s} {v:7d}  {100 * v / max(1, base):5.1f}%')
    if thoughts:
        print('  median thought of a trained call:', statistics.median(thoughts), 'tokens')
    print('  answers that open a turn are', dict(kinds))
    for x in short:
        print('  recall, for example: ...', x)
    if not n['trained answers that open a turn']:
        print('  WARNING: no trained answer opens a turn; a model trained on this has never seen how a task begins')
    if n['  of them empty']:
        print('  WARNING: empty answers open a turn; do not train on them')


if __name__ == '__main__':
    main()

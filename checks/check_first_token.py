"""Check 4: the first token of an adapter, before anything is run on tasks.

    python check_first_token.py --url http://127.0.0.1:8000/v1 --base BASE_MODEL --adapters NAME ... --requests first_requests.jsonl

Asks an OpenAI-compatible server (vLLM with the adapters loaded) for the first token of the reply to the first request of a
few tasks, and compares each adapter with the base: the probability that the reply ends at once, and the top token. Our
adapter v1b answered "end of turn" first with probability 0.5-0.7 and solved 1 of 52 tasks; this takes one minute and would
have said so. ``first_requests.jsonl``: one chat request a line ({"messages": [...], "tools": [...]}). Standard library only.
"""
import argparse
import json
import math
import urllib.request

END = ('<turn|>', '<eos>', '<end_of_turn>')


def ask(url, model, req):
    body = {**req, 'model': model, 'max_tokens': 1, 'temperature': 0, 'logprobs': True, 'top_logprobs': 20}
    q = urllib.request.Request(url.rstrip('/') + '/chat/completions', data=json.dumps(body).encode(),
                               headers={'Content-Type': 'application/json', 'Authorization': 'Bearer EMPTY'})
    r = json.loads(urllib.request.urlopen(q, timeout=300).read())
    top = r['choices'][0]['logprobs']['content'][0]['top_logprobs'] if r['choices'][0]['logprobs']['content'] else []
    p = {t['token']: math.exp(t['logprob']) for t in top}
    return sum(v for k, v in p.items() if k in END), max(p, key=p.get) if p else '(nothing: the reply ended at once)'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--url', default='http://127.0.0.1:8000/v1')
    ap.add_argument('--base', required=True)
    ap.add_argument('--adapters', nargs='+', required=True)
    ap.add_argument('--requests', required=True)
    ap.add_argument('--limit', type=float, default=0.05, help='warn above this probability of ending at once')
    a = ap.parse_args()
    reqs = [json.loads(x) for x in open(a.requests, encoding='utf-8') if x.strip()]
    bad = 0
    for m in [a.base, *a.adapters]:
        for i, r in enumerate(reqs):
            p, t = ask(a.url, m, r)
            warn = m != a.base and p > a.limit
            bad += warn
            print(f'{m:30s} request {i}: ends at once {p:.4f}, top token {t!r}{"   WARNING" if warn else ""}')
    raise SystemExit(1 if bad else 0)


if __name__ == '__main__':
    main()

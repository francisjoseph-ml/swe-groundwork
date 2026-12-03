"""Round-3 mining, new source (2026-11-17): fix commits from the recent history of repositories that already gave
valid tasks, under the same quality rules as ``r3_select`` (RFT_PLAN section 4).

    # laptop: working repositories, the date after which they have no candidate, every known fix hash
    python r3_gitlog.py repos --out DATA/r3g
    # hub box: clone, scan, select (no GitHub API: only git)
    python r3_gitlog.py scan --repos DATA/r3g/repos.tsv --hashes DATA/r3g/known_hashes.txt \
        --clones PATH --out PATH [--per-repo 10]
    python r3_gitlog.py pick --cands PATH --n 50 --per-repo 1 --out pilot.jsonl

A candidate is one commit C on the default branch's first-parent line, newer than every task we already have from
that repository, whose diff against its first parent (a merged pull request or a direct commit) splits into
- ``patch``: 1 to 80 changed lines in 1 to 5 non-test Python files, other non-test files only docs/changelog;
- ``test_patch``: at least one changed test Python file (the hidden tests);
- ``problem_statement``: the commit or pull-request text (``Merge pull request #N from ...`` line, ``(#N)`` and
  trailers removed), 15 to 6,000 characters without links; no added fix line of 20 or more characters in it;
- not a revert, not a bot, not a fix already known (normalised fix hash over every earlier source).
``base_commit`` = the first parent. Statements are commit/PR text, so this source is kept apart (``source`` =
``gitlog``) until we decides whether it joins the pool. Validity is measured by the usual build.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path

try:
    from r3_select import (MAX_STMT, MIN_STMT, URL, band, fix_info, is_doc, is_test, norm_repo,
                                   parse_patch)
except ImportError:  # run as a file
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from r3_select import (MAX_STMT, MIN_STMT, URL, band, fix_info, is_doc, is_test, norm_repo,
                                   parse_patch)

ROOT = Path(__file__).resolve().parents[2]
BOTS = re.compile(r'\[bot\]|dependabot|renovate|pre-commit-ci|github-actions|allcontributors', re.I)
TRAILER = re.compile(r'^(signed-off-by|co-authored-by|reviewed-by|acked-by|change-id|cc):', re.I)
MERGE_LINE = re.compile(r'^Merge (pull request|branch|remote-tracking branch) .*$', re.I)
PR_REF = re.compile(r'\s*\(#\d+\)\s*$')
# conventional-commit types that are not behaviour changes the tests can ask for
NOT_FIX = re.compile(r'^\s*(refactor|chore|style|ci|build|docs?|tests?|typing|lint|format|bump|release)(\(.*?\))?!?:', re.I)
# squash-merge noise: '* Update file.py', '* Merge branch ...', '* wip', '* lint'
NOISE = re.compile(r'^\s*[*-]\s*(update\s+\S+|merge.*|wip|lint(ing)?|format(ting)?|fix(ed)?\s+(typo|lint|tests?|ci)|apply suggestions? from code review|\[pre-commit\.ci\].*|pre-commit.*)\s*$', re.I)


def git(*args, cwd) -> str:
    return subprocess.run(['git', '-c', 'core.quotepath=off', *args], cwd=str(cwd), check=True,
                          capture_output=True, text=True, errors='replace').stdout


# ---------------------------------------------------------------- laptop: working repositories and known fixes
def cmd_repos(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    valid = set()
    for f in glob.glob(str(ROOT / 'runs/r3/final/x/*/valid_ids.txt')):
        valid |= {x.strip() for x in open(f, encoding='utf-8') if x.strip()}
    rows = []
    for f in ['DATA/r3b/candidates.jsonl', 'DATA/r3x/candidates_slim.jsonl',
              'DATA/r3l/candidates_slim.jsonl'] + glob.glob(str(ROOT / 'DATA/*.jsonl')):
        p = ROOT / f
        if p.exists():
            rows += [json.loads(x) for x in open(p, encoding='utf-8') if x.strip()]
    hashes, last, repo_of, works = set(), {}, {}, defaultdict(int)
    for r in rows:
        if (r.get('patch') or '').strip():
            hashes.add(fix_info(r['patch'])['hash'])
        repo = r.get('repo')
        if not repo:
            continue
        repo_of[r['instance_id']] = repo
        d = str(r.get('created_at') or '')[:10]
        if d and d > last.get(repo, ''):
            last[repo] = d
    for i in valid:
        if i in repo_of:
            works[repo_of[i]] += 1
    with open(out / 'repos.tsv', 'w', encoding='utf-8') as f:
        for repo in sorted(works):
            f.write(f'{repo}\t{last.get(repo, "2000-01-01")}\t{works[repo]}\n')
    (out / 'known_hashes.txt').write_text('\n'.join(sorted(hashes)) + '\n', encoding='utf-8')
    print(f'{len(valid)} valid ids, {len(works)} working repositories, {len(hashes)} known fix hashes, '
          f'{sum(1 for i in valid if i not in repo_of)} valid ids without a row')
    return 0


# ---------------------------------------------------------------- hub: scan the history
def statement(msg: str) -> str:
    lines = [x for x in msg.splitlines() if not MERGE_LINE.match(x.strip()) and not TRAILER.match(x.strip())
             and not NOISE.match(x) and not re.fullmatch(r'\s*-{3,}\s*', x)]
    text = '\n'.join(lines).strip()
    first, _, rest = text.partition('\n')
    text = (PR_REF.sub('', first) + ('\n' + rest if rest else '')).strip()
    return re.sub(r'\n{3,}', '\n\n', text)


def split_diff(diff: str) -> tuple[str, str]:
    """Per-file chunks of ``git diff``: test files to test_patch, the rest to patch."""
    chunks = re.split(r'(?m)^(?=diff --git )', diff)
    patch, tests = [], []
    for c in chunks:
        m = re.match(r'diff --git a/(.*?) b/(.*)$', c.splitlines()[0]) if c.startswith('diff --git ') else None
        if not m:
            continue
        (tests if is_test(m.group(2)) else patch).append(c)
    return ''.join(patch), ''.join(tests)


def scan_repo(repo: str, since: str, clones: Path, known: set, per_repo: int, max_commits: int, drops) -> list:
    d = clones / repo.replace('/', '__')
    if not (d / '.git').exists():
        r = subprocess.run(['git', 'clone', '-q', f'https://github.com/{repo}.git', str(d)],
                           capture_output=True, text=True, timeout=1200, env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})
        if r.returncode:
            drops['clone_failed'] += 1
            return []
    log = git('log', '--first-parent', f'--since={since}T23:59:59', f'-{max_commits}',
              '--format=%H%x00%P%x00%an%x00%aI%x00%B%x1e', 'HEAD', cwd=d)
    out, seen_stmt = [], []
    for rec in log.split('\x1e'):
        rec = rec.strip('\n')
        if not rec:
            continue
        sha, parents, author, date, msg = rec.split('\x00', 4)
        parents = parents.split()
        if not parents:
            continue
        if BOTS.search(author) or BOTS.search(msg.splitlines()[0] if msg else ''):
            drops['bot'] += 1
            continue
        if re.match(r'\s*revert', statement(msg), re.I):
            drops['revert'] += 1
            continue
        if NOT_FIX.match(statement(msg)):
            drops['not_fix_type'] += 1
            continue
        names = git('diff', '--name-only', parents[0], sha, cwd=d).split()
        if not any(is_test(n) and n.endswith('.py') for n in names):
            drops['no_test_py'] += 1
            continue
        src = [n for n in names if not is_test(n)]
        if not any(n.endswith(('.py', '.pyi')) for n in src):
            drops['no_src_py'] += 1
            continue
        if any(not n.endswith(('.py', '.pyi')) and not is_doc(n) for n in src):
            drops['other_files'] += 1
            continue
        diff = git('diff', '--no-color', '--no-ext-diff', '--binary', parents[0], sha, cwd=d)
        patch, test_patch = split_diff(diff)
        fi = fix_info(patch)
        if not (1 <= fi['lines'] <= 80 and 1 <= fi['py_files'] <= 5) or fi['other_files']:
            drops['fix_size'] += 1
            continue
        if fi['hash'] in known:
            drops['known_fix'] += 1
            continue
        st = statement(msg)
        bare = URL.sub('', st).strip()
        if not (MIN_STMT <= len(bare) <= MAX_STMT):
            drops['statement_len'] += 1
            continue
        if any(x in st for x in fi['added']):
            drops['leak'] += 1
            continue
        low = st.lower()
        if any(_similar(low, s) for s in seen_stmt):
            drops['similar_statement'] += 1
            continue
        seen_stmt.append(low)
        known.add(fi['hash'])
        short = repo.split('/')[-1]
        out.append({'instance_id': f'{short}_{sha[:8]}', 'repo': repo, 'base_commit': parents[0],
                    'fix_commit': sha, 'problem_statement': st, 'patch': patch, 'test_patch': test_patch,
                    'hints_text': '', 'created_at': date, 'source': 'gitlog', 'fix_lines': fi['lines'],
                    'band': band(fi['lines']), 'norm_repo': norm_repo(repo), 'merge': len(parents) > 1})
        if len(out) >= per_repo:
            break
    return out


def _similar(a: str, b: str) -> bool:
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio() > 0.9


def cmd_scan(a) -> int:
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    clones = Path(a.clones).expanduser()
    clones.mkdir(parents=True, exist_ok=True)
    known = {x.strip() for x in open(a.hashes, encoding='utf-8') if x.strip()}
    repos = [x.rstrip('\n').split('\t') for x in open(a.repos, encoding='utf-8') if x.strip()]
    if a.limit:
        repos = repos[:a.limit]
    drops: Counter = Counter()

    def one(rr):
        repo, since = rr[0], rr[1]
        try:
            return scan_repo(repo, since, clones, known, a.per_repo, a.max_commits, drops)
        except Exception as exc:  # counted, never silent
            drops['scan_error'] += 1
            print(f'scan error {repo}: {type(exc).__name__}: {str(exc)[:200]}', flush=True)
            return []

    n = 0
    with open(a.out, 'w', encoding='utf-8') as f, ThreadPoolExecutor(a.jobs) as ex:
        for rows in ex.map(one, repos):
            for r in rows:
                f.write(json.dumps(r) + '\n')
                n += 1
    by_band = Counter(json.loads(x)['band'] for x in open(a.out, encoding='utf-8'))
    rep = {'repos': len(repos), 'candidates': n, 'bands': dict(by_band), 'drops': dict(drops)}
    Path(a.out).with_suffix('.report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    return 0


def cmd_pick(a) -> int:
    rows = [json.loads(x) for x in open(a.cands, encoding='utf-8') if x.strip()]
    skip = set()
    for f in a.skip or []:
        skip |= {json.loads(x)['instance_id'] for x in open(f, encoding='utf-8') if x.strip()}
    rng = random.Random(a.seed)
    by = defaultdict(list)
    for r in rows:
        if r['instance_id'] not in skip:
            by[r['repo']].append(r)
    repos = sorted(by)
    rng.shuffle(repos)
    out = []
    for repo in repos:
        out += by[repo][:a.per_repo]
        if a.n and len(out) >= a.n:
            out = out[:a.n]
            break
    with open(a.out, 'w', encoding='utf-8') as f:
        for r in out:
            f.write(json.dumps(r) + '\n')
    print(f'{len(out)} picked from {len(rows)} ({len({r["repo"] for r in out})} repositories)')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('repos')
    r.add_argument('--out', default=str(ROOT / 'DATA/r3g'))
    s = sp.add_parser('scan')
    s.add_argument('--repos', required=True)
    s.add_argument('--hashes', required=True)
    s.add_argument('--clones', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--per-repo', type=int, default=10)
    s.add_argument('--max-commits', type=int, default=3000)
    s.add_argument('--jobs', type=int, default=8)
    s.add_argument('--limit', type=int, default=0)
    p = sp.add_parser('pick')
    p.add_argument('--cands', required=True)
    p.add_argument('--n', type=int, default=0)
    p.add_argument('--per-repo', type=int, default=1)
    p.add_argument('--seed', type=int, default=20261117)
    p.add_argument('--skip', nargs='*')
    p.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    return {'repos': cmd_repos, 'scan': cmd_scan, 'pick': cmd_pick}[a.cmd](a)


if __name__ == '__main__':
    raise SystemExit(main())

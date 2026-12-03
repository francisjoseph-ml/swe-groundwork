"""Round-3 task candidates (docs/RFT_PLAN.md section 4): every quality rule that can be checked before a build.

    python r3_select.py --out DATA/r3 [--g0 50,50] [--seed 20261115]

Sources, in priority order (a duplicate keeps the first):
1. today's pool (the 590 collected tasks, ``lab/gcp/tasks/r2/pool_*.txt``; idea 1 is a subset of it), rows from
   ``data/tasks``; deduplicated by the same rules, so their copies are found too;
2. Mobassir's non-leaky set (``DATA/ext_mobassir_train_noleak.jsonl``), tasks not built yet;
3. SWE-rebench-leaderboard (Nebius, CC-BY-4.0, ``data/ext/swe_rebench_lb``; tasks from 2025-01 to 2026-03);
4. SWE-rebench (Nebius, CC-BY-4.0, ``data/ext/swe_rebench``), newest first, at most 5 per repository.

Rules (each drop is counted by reason and source in ``report.json``):
- held-out: no task from the 9 held-out repositories (``holdout1_valid.txt`` + ``holdout2_eval.txt``) or a repository
  under another name (``FORKS``, e.g. cytoolz; near misses such as markdown-it-py are listed in the report and
  kept), and no task whose normalised fix equals a held-out task's;
- statement 15 to 6,000 characters once links are removed (the scorer's own statements are often bare PR titles);
- fix 1 to 80 changed lines (added or removed, blank lines not counted) in at most 5 non-test Python files; other
  non-test files only documentation or changelog;
- leak: no added fix line of 20 or more characters (stripped) verbatim in the statement; ``leak_flag`` rows out;
- duplicates: one per (normalised repository, base commit), one per normalised fix, and within a repository one of
  any statements more than 90% similar;
- breadth: at most 25 tasks per normalised repository over the whole pool.
Hints are blanked for new tasks: the scorer's public tasks carry none, and the task message prints them (rule 12).
Validity in Kaggle's image and test time are measured later by the build (``lab/gcp/ext_build.sh``).
"""

from __future__ import annotations

import argparse
import difflib
import glob
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / 'lab/gcp/tasks/r2'
MAX_PER_REPO, REBENCH_PER_REPO = 25, 5
# Statement floor 15, not 150 (RFT_PLAN rule 3 corrected 2026-11-15): 37 of the 129 public tasks have under 150
# characters once links are removed (PR titles such as "fix fonts / Fixes"); the scorer's statements are this terse.
MIN_STMT, MAX_STMT = 15, 6000
FORKS = {'cytoolz'}  # ports or forks of a held-out repository under another name
DOC_SUFFIXES = {'.md', '.rst', '.txt', '.adoc'}
DOC_DIRS = ('docs/', 'doc/', 'changelog.d/', 'changes/', 'newsfragments/', 'news/', '.changeset/')
DOC_NAMES = ('changelog', 'changes', 'history', 'news', 'authors', 'contributors', 'release')
URL = re.compile(r'https?://\S+')


def norm_repo(repo: str) -> str:
    return repo.split('/')[-1].lower().replace('-', '_').replace('.', '_')


def core(name: str) -> str:
    n = name
    for p in ('python_', 'py_'):
        if n.startswith(p):
            n = n[len(p):]
    for s in ('_py', '_python'):
        if n.endswith(s):
            n = n[:-len(s)]
    return n


def is_test(path: str) -> bool:
    p = path.lower()
    parts = p.split('/')
    name = parts[-1]
    return (any(x in ('test', 'tests', 'testing', 'unittests', 'unit_tests') for x in parts[:-1])
            or name.startswith('test_') or name.endswith('_test.py') or name == 'conftest.py'
            or name in ('tests.py', 'test.py'))


def is_doc(path: str) -> bool:
    p = path.lower()
    name = p.split('/')[-1]
    return (Path(p).suffix in DOC_SUFFIXES or p.startswith(DOC_DIRS)
            or any(name.startswith(d) for d in DOC_NAMES))


def parse_patch(patch: str) -> dict[str, dict[str, list[str]]]:
    """Changed lines per file; file headers are ``---``/``+++`` pairs (with or without ``diff --git``)."""
    files: dict[str, dict[str, list[str]]] = {}
    cur = None
    lines = patch.splitlines()
    for k, line in enumerate(lines):
        if line.startswith('diff --git '):
            m = re.match(r'diff --git a/(.*?) b/(.*)$', line)
            if m:  # registered even without hunks (binary or mode-only changes count as files touched)
                files.setdefault(m.group(2), {'add': [], 'rem': []})
            cur = None
        elif line.startswith('--- ') and k + 1 < len(lines) and lines[k + 1].startswith('+++ '):
            old, new = line[4:].split('\t')[0], lines[k + 1][4:].split('\t')[0]
            path = old if new == '/dev/null' else new
            path = path[2:] if path.startswith(('a/', 'b/')) else path
            cur = files.setdefault(path, {'add': [], 'rem': []})
        elif cur is None or (line.startswith('+++ ') and k > 0 and lines[k - 1].startswith('--- ')):
            continue
        elif line.startswith('+'):
            cur['add'].append(line[1:])
        elif line.startswith('-'):
            cur['rem'].append(line[1:])
    return files


def fix_info(patch: str) -> dict:
    files = parse_patch(patch)
    src = {p: d for p, d in files.items() if not is_test(p)}
    py = {p: d for p, d in src.items() if p.endswith(('.py', '.pyi'))}
    other = [p for p in src if p not in py and not is_doc(p)]
    lines = sum(1 for d in py.values() for x in d['add'] + d['rem'] if x.strip())
    norm = sorted(k + '|' + re.sub(r'\s+', '', x) for d in py.values() for k in ('add', 'rem')
                  for x in d[k] if x.strip())
    added = [x.strip() for d in py.values() for x in d['add'] if len(x.strip()) >= 20]
    return {'lines': lines, 'py_files': len(py), 'other_files': other, 'added': added,
            'hash': hashlib.sha1('\n'.join(norm).encode()).hexdigest()}


PERMISSIVE = re.compile(r'\b(MIT|Apache|BSD|ISC|Unlicense|CC0|Creative Commons Zero|Zope|PSF|Python Software|Zlib|'
                        r'X11|0BSD|Expat|PostgreSQL)\b', re.I)


def permissive(name: str | None) -> bool:
    """Source licence permissive (RFT_PLAN section 3): MIT/Apache/BSD/ISC-like, nothing copyleft, not unknown."""
    return bool(name) and bool(PERMISSIVE.search(name)) and not re.search(r'GPL|Mozilla|\bMPL\b|\bEPL\b|CDDL', name, re.I)


def band(n: int) -> str:
    return '1-10' if n <= 10 else '11-30' if n <= 30 else '31-80' if n <= 80 else '81+'


def read_ids(pattern: str) -> list[str]:
    out = []
    for f in sorted(glob.glob(str(TASKS / pattern))):
        out += [x.strip() for x in open(f, encoding='utf-8') if x.strip()]
    return out


def local_rows() -> dict[str, dict]:
    rows = {}
    for f in sorted(glob.glob(str(ROOT / 'DATA/*.jsonl'))) + [str(ROOT / 'data/competition_2026-10-13/tasks.jsonl')]:
        for x in open(f, encoding='utf-8'):
            if x.strip():
                r = json.loads(x)
                if (r.get('patch') or '').strip() and r['instance_id'] not in rows:
                    rows[r['instance_id']] = r
    return rows


def rebench_rows(paths: list[str], source: str) -> list[dict]:
    import pyarrow.parquet as pq
    cols = ['instance_id', 'repo', 'base_commit', 'problem_statement', 'patch', 'test_patch', 'created_at',
            'FAIL_TO_PASS', 'PASS_TO_PASS', 'install_config']
    out = []
    for p in paths:
        t = pq.read_table(p)
        names = set(t.column_names)
        for r in t.select([c for c in cols + ['license_name'] if c in names]).to_pylist():
            ic = r.pop('install_config') or {}
            r['python'] = str(ic.get('python') or '')
            r['created_at'] = str(r['created_at'])
            r['hints_text'] = ''
            r['source'] = source
            out.append(r)
    return out


def v2_rows(path: str) -> list[dict]:
    """SWE-rebench-V2 (Nebius, CC-BY-4.0): Python rows only; statements are the original issue text, as in V1."""
    import pyarrow.parquet as pq
    cols = ['instance_id', 'repo', 'base_commit', 'problem_statement', 'patch', 'test_patch', 'created_at',
            'FAIL_TO_PASS', 'PASS_TO_PASS', 'install_config', 'license', 'language']
    out = []
    for r in pq.read_table(path, columns=cols).to_pylist():
        if r.pop('language') != 'python':
            continue
        ic = r.pop('install_config') or {}
        r['python'] = str(ic.get('python') or '')
        r['license_name'] = r.pop('license')
        r['created_at'] = str(r['created_at'])
        r['hints_text'] = ''
        r['source'] = 'rebench_v2'
        out.append(r)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'DATA/r3'))
    ap.add_argument('--g0', default='50,50', help='Mobassir,SWE-rebench sample sizes for the G0 pilot (0,0: none)')
    ap.add_argument('--seed', type=int, default=20261115)
    ap.add_argument('--rebench-per-repo', type=int, default=REBENCH_PER_REPO,
                    help='cap per repository for the SWE-rebench sources (25 since G0: validity is per repository, '
                         'so working repositories are expanded up to the general cap)')
    ap.add_argument('--v2', action='store_true', help='add SWE-rebench-V2 Python rows (data/ext/swe_rebench_v2)')
    ap.add_argument('--max-per-repo', type=int, default=MAX_PER_REPO,
                    help='general cap per repository over the whole pool (25 in the plan)')
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = local_rows()

    held_ids = read_ids('holdout1_valid.txt') + read_ids('holdout2_eval.txt')
    held_names = {core(norm_repo(rows[i]['repo'])) for i in held_ids}
    held_fix = {fix_info(rows[i]['patch'])['hash'] for i in held_ids}
    pool_ids = read_ids('pool_*.txt')
    built = set()
    for f in glob.glob(str(ROOT / 'DATA/ext_batch*.jsonl')):
        built |= {json.loads(x)['instance_id'] for x in open(f, encoding='utf-8') if x.strip()}

    cands: list[dict] = []
    for i in pool_ids:
        cands.append(dict(rows[i], source='pool'))
    for x in open(ROOT / 'DATA/ext_mobassir_train_noleak.jsonl', encoding='utf-8'):
        if x.strip():
            r = json.loads(x)
            if r['instance_id'] not in built:
                cands.append(dict(r, source='mobassir', hints_text=''))
    lb = rebench_rows(sorted(glob.glob(str(ROOT / 'data/ext/swe_rebench_lb/*.parquet'))), 'rebench_lb')
    rb = rebench_rows(sorted(glob.glob(str(ROOT / 'data/ext/swe_rebench/test-*.parquet'))), 'rebench')
    lic = {r['repo']: r.get('license_name') for r in rb if r.get('license_name')}
    for r in lb:  # the leaderboard rows carry no licence: take the repository's from the main set
        r['license_name'] = lic.get(r['repo'])
    for r in sorted(lb, key=lambda r: r['created_at'], reverse=True):
        cands.append(r)
    if args.v2:
        for r in sorted(v2_rows(str(ROOT / 'data/ext/swe_rebench_v2/train.parquet')), key=lambda r: r['created_at'],
                        reverse=True):
            cands.append(r)
    for r in sorted(rb, key=lambda r: r['created_at'], reverse=True):
        cands.append(r)

    drops: dict[str, Counter] = defaultdict(Counter)
    seen_commit, seen_fix = {}, {}
    stmts_by_repo: dict[str, list[tuple[str, str]]] = defaultdict(list)
    per_repo, rebench_per_repo = Counter(), Counter()
    held_repos_hit, dup_pairs = Counter(), []
    kept = []
    for r in cands:
        src, iid = r['source'], r['instance_id']
        name = norm_repo(r['repo'])
        if core(name) in held_names or name in FORKS:
            drops[src]['held_out_repo'] += 1
            held_repos_hit[r['repo']] += 1
            continue
        if src.startswith('rebench') and not permissive(r.get('license_name')):
            drops[src]['licence_unknown_or_not_permissive'] += 1
            continue
        fi = fix_info(r['patch'] or '')
        if fi['hash'] in held_fix:
            drops[src]['held_out_fix'] += 1
            continue
        if r.get('leak_flag'):
            drops[src]['leak_flag'] += 1
            continue
        stmt = r.get('problem_statement') or ''
        bare = URL.sub('', stmt).strip()
        if not MIN_STMT <= len(bare) <= MAX_STMT:
            drops[src]['statement_length'] += 1
            continue
        if fi['lines'] < 1 or fi['py_files'] < 1:
            drops[src]['no_python_fix'] += 1
            continue
        if fi['lines'] > 80:
            drops[src]['fix_over_80'] += 1
            continue
        if fi['py_files'] > 5:
            drops[src]['fix_over_5_files'] += 1
            continue
        if fi['other_files']:
            drops[src]['non_python_change'] += 1
            continue
        if any(a in stmt for a in fi['added']):
            drops[src]['leaky_statement'] += 1
            continue
        key = (name, r['base_commit'])
        if key in seen_commit:
            drops[src]['dup_commit'] += 1
            dup_pairs.append((seen_commit[key], iid, 'commit'))
            continue
        if fi['hash'] in seen_fix:
            drops[src]['dup_fix'] += 1
            dup_pairs.append((seen_fix[fi['hash']], iid, 'fix'))
            continue
        similar = None
        for oid, o in stmts_by_repo[name]:
            sm = difflib.SequenceMatcher(None, o, stmt, autojunk=False)
            if sm.real_quick_ratio() > 0.9 and sm.quick_ratio() > 0.9 and sm.ratio() > 0.9:
                similar = oid
                break
        if similar:
            drops[src]['dup_statement'] += 1
            dup_pairs.append((similar, iid, 'statement'))
            continue
        if src.startswith('rebench') and rebench_per_repo[name] >= args.rebench_per_repo:
            drops[src]['rebench_repo_cap'] += 1
            continue
        if per_repo[name] >= args.max_per_repo:
            drops[src]['repo_cap_25'] += 1
            continue
        seen_commit[key] = iid
        seen_fix[fi['hash']] = iid
        stmts_by_repo[name].append((iid, stmt))
        per_repo[name] += 1
        if src.startswith('rebench'):
            rebench_per_repo[name] += 1
        r = dict(r, fix_lines=fi['lines'], band=band(fi['lines']), norm_repo=name)
        kept.append(r)

    with open(out / 'candidates.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    (out / 'duplicates.tsv').write_text(''.join(f'{a}\t{b}\t{k}\n' for a, b, k in dup_pairs), encoding='utf-8')

    # G0 sample: new tasks only, seeded, spread evenly over the three bands
    rng = random.Random(args.seed)
    n_mob, n_rb = (int(x) for x in args.g0.split(','))
    sample = []
    for srcs, n in ((('mobassir',), n_mob), (('rebench', 'rebench_lb'), n_rb)):
        pool = [r for r in kept if r['source'] in srcs]
        by_band = defaultdict(list)
        for r in pool:
            by_band[r['band']].append(r)
        bands = ['1-10', '11-30', '31-80']
        for k, b in enumerate(bands):
            want = n // 3 + (1 if k < n % 3 else 0)
            take = by_band[b][:]
            rng.shuffle(take)
            sample += take[:want]
    if sample:
        with open(out / 'g0_sample.jsonl', 'w', encoding='utf-8', newline='\n') as f:
            for r in sample:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

    srcs = ['pool', 'mobassir', 'rebench_lb', 'rebench_v2', 'rebench']
    near = Counter(r['repo'] for r in cands if any(h in norm_repo(r['repo']) for h in held_names)
                   and not (core(norm_repo(r['repo'])) in held_names or norm_repo(r['repo']) in FORKS))
    report = {
        'sources_in': dict(Counter(r['source'] for r in cands)),
        'kept': {s: dict(Counter(r['band'] for r in kept if r['source'] == s)) for s in srcs},
        'kept_total': len(kept),
        'kept_repos': len(per_repo),
        'drops': {s: dict(drops[s]) for s in srcs},
        'held_names': sorted(held_names),
        'held_repos_excluded': dict(held_repos_hit.most_common()),
        'held_name_near_misses_kept': dict(near.most_common()),
        'g0_sample': {f'{s}|{b}': n for (s, b), n in Counter((r['source'], r['band']) for r in sample).items()},
    }
    (out / 'report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps(report, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

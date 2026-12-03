"""Check 5: is the task winnable here, and is it not already solved? Run it in the same image the agent will run in.

    python check_reference.py task.json --repo CHECKOUT [--repeats 3] [--test-cmd "python -m pytest -q"]
    python check_reference.py --packages mine.txt theirs.txt        (two outputs of "pip list --format=freeze")

``task.json`` holds base_commit, patch, test_patch. On a fresh copy of the checkout each time:
  empty:      test_patch alone must FAIL
  reference:  patch + test_patch must PASS
Both repeated; a task that changes its answer is unstable. Nine of 37 failures of our baseline turned out to be our lab's
fault (packages the scorer has and we had not), and 1 in 250 tasks changed their answer from run to run, so compare the
package lists first. The tests of the repository run on your machine: use a container. Standard library and git only.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def sh(cmd, cwd, timeout=1800, **k):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, **k)


def apply(patch, cwd):
    r = subprocess.run(['git', 'apply', '--whitespace=nowarn', '-'], cwd=cwd, input=patch.encode(), capture_output=True)
    return None if r.returncode == 0 else r.stderr.decode(errors='replace')[:200]


def once(task, repo, with_fix, test_cmd):
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / 'repo'
        r = sh(['git', 'clone', '-q', '--no-hardlinks', str(Path(repo).resolve()), str(d)], t)
        if r.returncode:
            return 'error: clone: ' + r.stderr[:200]
        r = sh(['git', 'checkout', '-q', task['base_commit']], d)
        if r.returncode:
            return 'error: checkout: ' + r.stderr[:200]
        for p in ([task['patch']] if with_fix else []) + [task['test_patch']]:
            e = apply(p, d)
            if e:
                return 'error: patch does not apply: ' + e
        files = [f for f in re.findall(r'^\+\+\+ b/(\S+\.py)$', task['test_patch'], re.M) if 'conftest' not in f]
        if not files:
            return 'error: the test patch changes no .py file'
        try:
            r = sh([*test_cmd.split(), *files], d)
        except subprocess.TimeoutExpired:
            return 'error: tests timed out'
        missing = re.findall(r"No module named '([\w.]+)'", r.stdout + r.stderr)
        return ('pass' if r.returncode == 0 else 'fail') + (f' (missing package: {sorted(set(missing))})' if missing and r.returncode else '')


def packages(a, b):
    def read(p):
        return dict(x.strip().lower().replace('_', '-').split('==', 1) for x in Path(p).read_text(encoding='utf-8').splitlines() if '==' in x)
    x, y = read(a), read(b)
    only_a, only_b, differ = sorted(set(x) - set(y)), sorted(set(y) - set(x)), sorted(k for k in set(x) & set(y) if x[k] != y[k])
    print(f'{len(x)} and {len(y)} packages; only in the first {len(only_a)}, only in the second {len(only_b)}, other version {len(differ)}')
    for k in only_a[:20]:
        print('  only first ', k, x[k])
    for k in only_b[:20]:
        print('  only second', k, y[k])
    for k in differ[:20]:
        print('  differs    ', k, x[k], y[k])
    return 1 if only_a or only_b or differ else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('task', nargs='?')
    ap.add_argument('--repo')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--test-cmd', default=f'{sys.executable} -m pytest -q -p no:cacheprovider')
    ap.add_argument('--packages', nargs=2)
    a = ap.parse_args()
    if a.packages:
        return packages(*a.packages)
    assert shutil.which('git'), 'git is needed'
    task = json.loads(Path(a.task).read_text(encoding='utf-8'))
    empty = [once(task, a.repo, False, a.test_cmd) for _ in range(a.repeats)]
    ref = [once(task, a.repo, True, a.test_cmd) for _ in range(a.repeats)]
    ok = all(x.startswith('fail') for x in empty) and all(x == 'pass' for x in ref)
    print('empty patch:', empty)
    print('reference:  ', ref)
    print('VALID' if ok else 'UNSTABLE' if len(set(empty)) > 1 or len(set(ref)) > 1 else 'NOT VALID')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())

"""Recompute every number the paper takes from the released runs.

Usage:  python paper_numbers.py PATH_TO_DATASET [--json OUT.json]

PATH_TO_DATASET is a local copy of the Hugging Face dataset (the folder that holds runs31/, runs_e4b/, runs_teacher/, tasks/).
Reads only; needs pyarrow. Numbers that come from experiments rather than from the rows (board scores, Kaggle-harness
results, training checks) are in experiments/experiments.jsonl and in Table 3 of the paper, not here.
"""
import argparse
import collections
import json
import math
import statistics
from pathlib import Path

import pyarrow.parquet as pq

COLS = ['run_id', 'group', 'arm', 'selection', 'task_id', 'repo', 'date_utc', 'solved', 'outcome', 'ended', 'tool_calls',
        'seconds', 'limits', 'reference_files', 'reference_files_edited', 'scratch_files_in_patch', 'flag_thought_recalls_fix',
        'completion_tokens', 'failed_edits', 'summaries_made', 'repeated_calls', 'flag_empty_patch', 'patch', 'adapter']
SETS = {'31B': 'runs31', 'E4B': 'runs_e4b', 'teacher': 'runs_teacher'}


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def median(xs):
    return statistics.median(xs) if xs else None


def endings(failed):
    """Mutually exclusive endings of failed runs. 'Used every call': the run reached the cap on counted tool calls
    (submit_patch and get_status are not counted, so many of these runs then submitted)."""
    out = collections.Counter()
    for r in failed:
        cap = r['limits']['tool_calls']
        if r['ended'] == 'time_limit':
            out['time_limit'] += 1
        elif r['tool_calls'] >= cap:
            out['used_every_call'] += 1
        elif r['ended'] == 'stopped_by_itself':
            out['submitted_with_budget_left'] += 1
        else:
            out['other'] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--json')
    a = ap.parse_args()
    D = Path(a.data)
    res = {}
    rows = {k: pq.read_table(D / v / 'runs.parquet', columns=COLS).to_pylist() for k, v in SETS.items()}

    # Table 1
    all_tasks, all_repos = set(), set()
    for name, rs in rows.items():
        plain = [r for r in rs if r['selection'] == 'all' and r['arm'] in ('plain', 'teacher')]
        solved = [r for r in rs if r['solved']]
        by_task = collections.defaultdict(list)
        for r in plain:
            by_task[r['task_id']].append(r['solved'])
        all_tasks |= {r['task_id'] for r in rs}
        all_repos |= {r['repo'] for r in rs}
        dates = sorted(r['date_utc'] for r in rs if r['date_utc'])
        res[name] = {
            'runs': len(rs), 'solved': len(solved), 'failed': len(rs) - len(solved),
            'tasks': len({r['task_id'] for r in rs}), 'repos': len({r['repo'] for r in rs}),
            'first_day': dates[0], 'last_day': dates[-1],
            'tasks_with_a_solved_run': len({r['task_id'] for r in solved}),
            'plain_runs': len(plain), 'plain_solved': sum(r['solved'] for r in plain),
            'plain_solve_pct': pct(sum(r['solved'] for r in plain), len(plain)),
            'tasks_plain_both_solved_and_failed': sum(1 for v in by_task.values() if any(v) and not all(v)),
            'solved_with_scratch_file': sum(1 for r in solved if r['scratch_files_in_patch']),
            'recall_flag_runs': sum(1 for r in rs if r['flag_thought_recalls_fix']),
            'completion_tokens': sum(r['completion_tokens'] or 0 for r in rs),
        }
    res['all'] = {'runs': sum(res[k]['runs'] for k in SETS), 'solved': sum(res[k]['solved'] for k in SETS),
                  'tasks': len(all_tasks), 'repos': len(all_repos)}
    res['all']['failed'] = res['all']['runs'] - res['all']['solved']

    # Table 2 and Figure 1: failed runs of the plain agent (selection "all")
    for name, rs in rows.items():
        plain = [r for r in rs if r['selection'] == 'all' and r['arm'] in ('plain', 'teacher')]
        f = [r for r in plain if not r['solved']]
        s = [r for r in plain if r['solved']]
        some = sum(1 for r in f if (r['reference_files_edited'] or 0) >= 1)
        every = sum(1 for r in f if r['reference_files'] and r['reference_files_edited'] == r['reference_files'])
        oc = collections.Counter(r['outcome'] for r in f)
        en = endings(f)
        left = [r for r in f if r['ended'] == 'stopped_by_itself' and r['tool_calls'] < r['limits']['tool_calls']]
        res[name]['failed_plain'] = {
            'n': len(f),
            'edited_a_main_file': some, 'edited_a_main_file_pct': pct(some, len(f)),
            'edited_every_main_file': every, 'edited_every_main_file_pct': pct(every, len(f)),
            'edited_other_files_only': oc['edited_other_files_only'], 'empty_patch': oc['empty_patch'],
            'patch_did_not_apply': oc['patch_did_not_apply'],
            'ended_label_stopped_by_itself': sum(1 for r in f if r['ended'] == 'stopped_by_itself'),
            'endings': dict(en), 'endings_pct': {k: pct(v, len(f)) for k, v in en.items()},
            'reached_call_cap_any_ending': sum(1 for r in f if r['tool_calls'] >= r['limits']['tool_calls']),
            'median_calls_submitted_with_budget_left': median([r['tool_calls'] for r in left]),
            'median_seconds_submitted_with_budget_left': round(median([r['seconds'] for r in left]) or 0),
            'median_calls_solved_plain': median([r['tool_calls'] for r in s]),
            'median_seconds_solved_plain': round(median([r['seconds'] for r in s]) or 0),
            'with_a_failed_edit': sum(1 for r in f if r['failed_edits']),
            'with_a_summary': sum(1 for r in f if r['summaries_made']),
        }

    # Two independent attempts of the plain 31B agent on the same tasks (groups f31_a1 and f31_a2)
    r31 = rows['31B']
    a1 = {r['task_id']: r['solved'] for r in r31 if r['group'] == 'f31_a1'}
    a2 = {r['task_id']: r['solved'] for r in r31 if r['group'] == 'f31_a2'}
    both = sorted(set(a1) & set(a2))
    res['two_attempts_31B'] = {
        'tasks': len(both),
        'one_attempt_pct': pct(sum(a1[t] for t in both) + sum(a2[t] for t in both), 2 * len(both)),
        'either_attempt_pct': pct(sum(1 for t in both if a1[t] or a2[t]), len(both)),
        'attempts_disagree': sum(1 for t in both if a1[t] != a2[t]),
    }

    # Paired comparisons recorded in the rows
    def group_solved(rs, g, arm=None):
        x = [r for r in rs if r['group'] == g and (arm is None or r['arm'] == arm)]
        return sum(r['solved'] for r in x), len(x)
    e4 = rows['E4B']
    pairs = {}
    for g in ('gfa_p31a', 'gfb_p31a', 'gfa_e31a', 'gfa_e31a8', 'gfb_e31a', 'idea1_a1', 'idea1_rep', 'idea1_def'):
        pairs[g] = group_solved(r31, g)
    for g in ('b_sft1', 'b_plain', 'a_sft1', 'a_dpo1', 'e4b_base_ho', 'scr_base', 'scr_base2', 'scr_ma', 'scr_ma_r2', 'scr_a1'):
        pairs[g] = group_solved(e4, g)
    for arm in ('plain', 'adapter cf128', 'adapter cf512'):
        pairs['cfs ' + arm] = group_solved(e4, 'cfs', arm)
    res['groups'] = {k: {'solved': v[0], 'runs': v[1]} for k, v in pairs.items()}

    # Spread of the paired difference on E4B set B (141 tasks x 4 runs an arm, one server, one session)
    pl, sf = collections.Counter(), collections.Counter()
    for r in e4:
        if r['group'] == 'b_plain':
            pl[r['task_id']] += r['solved']
        elif r['group'] == 'b_sft1':
            sf[r['task_id']] += r['solved']
    ts = sorted(set(pl) | set(sf))
    d = [sf[t] - pl[t] for t in ts]
    res['setB_paired'] = {'tasks': len(ts), 'sft1': sum(sf.values()), 'plain': sum(pl.values()),
                          'sd_of_total_difference': round(math.sqrt(len(d)) * statistics.stdev(d), 1)}

    # Adapter a1 (E4B trained on the 31B's solved runs): repeated calls and empty patches
    def rep(g):
        x = [r for r in e4 if r['group'] == g]
        return {'runs': len(x), 'repeated_calls': sum(r['repeated_calls'] or 0 for r in x),
                'no_patch': sum(1 for r in x if r['flag_empty_patch'] or not (r['patch'] or '').strip())}
    res['a1_screen'] = {g: rep(g) for g in ('scr_a1', 'e4b_base_ho', 'scr_base', 'scr_base2')}

    # Tasks
    own = pq.read_table(D / 'tasks' / 'own_tasks.parquet', columns=['repo', 'stable_runs', 'repo_licence']).to_pylist()
    ext = pq.read_table(D / 'tasks' / 'external_ids.parquet', columns=['source']).to_pylist()
    res['tasks'] = {'own': len(own), 'own_repos': len({r['repo'] for r in own}),
                    'own_stable': dict(collections.Counter(r['stable_runs'] for r in own)),
                    'own_licences': dict(collections.Counter(r['repo_licence'] for r in own)),
                    'external': len(ext), 'external_sources': dict(collections.Counter(r['source'] for r in ext))}

    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()

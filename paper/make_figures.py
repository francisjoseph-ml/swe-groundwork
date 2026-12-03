"""Draw the paper's two figures as SVG from paper_numbers.py output and the board scores in this file.

Usage:  python make_figures.py NUMBERS.json OUT_DIR
"""
import json
import sys
from pathlib import Path

INK, INK2, GRID, SURF = '#191919', '#666666', '#d9d9d9', '#ffffff'
C = ['#257de0', '#f47230', '#00b894', '#f2a600']          # categorical slots 1-4, fixed order
FONT = "font-family=\"Helvetica, Arial, sans-serif\""


def text(x, y, s, size=11, anchor='start', color=INK, weight='normal'):
    s = s.replace('&', '&amp;').replace('<', '&lt;')
    return f'<text x="{x:.1f}" y="{y:.1f}" {FONT} font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def stacked_panel(x0, y0, w, title, rows, cats, out):
    """rows: [(label, [counts...])]; cats: [(name, color)]. 100% stacked bars with 2px gaps and direct labels."""
    out.append(text(x0, y0, title, 12, weight='bold'))
    lab_w, bar_h, gap = 52, 26, 16
    y = y0 + 16
    for label, counts in rows:
        n = sum(counts)
        out.append(text(x0, y + bar_h / 2 + 4, label, 11))
        out.append(text(x0, y + bar_h / 2 + 17, f'{n:,} runs', 9, color=INK2))
        x = x0 + lab_w
        span = w - lab_w
        for (name, col), k in zip(cats, counts):
            seg = span * k / n
            if seg <= 0:
                continue
            ww = max(seg - 2, 0.6)
            out.append(f'<rect x="{x:.1f}" y="{y}" width="{ww:.1f}" height="{bar_h}" rx="2" fill="{col}"/>')
            p = 100 * k / n
            if seg > 34:
                out.append(text(x + ww / 2, y + bar_h / 2 + 4, f'{p:.0f}%' if p >= 1 else '<1%', 10.5, 'middle', '#ffffff' if col in (C[0],) else INK, 'bold'))
            x += seg
        y += bar_h + gap
    # legend
    lx, ly = x0 + lab_w, y + 2
    for name, col in cats:
        out.append(f'<rect x="{lx}" y="{ly - 9}" width="10" height="10" rx="2" fill="{col}"/>')
        out.append(text(lx + 14, ly, name, 10))
        lx += 14 + 6.0 * len(name) + 16
        if lx > x0 + w - 60:
            lx, ly = x0 + lab_w, ly + 15
    return ly


def fig1(nums, path):
    def where(k):
        f = nums[k]['failed_plain']
        every, some = f['edited_every_main_file'], f['edited_a_main_file'] - f['edited_every_main_file']
        return [every, some, f['edited_other_files_only'], f['empty_patch'] + f['patch_did_not_apply']]

    def how(k):
        e = nums[k]['failed_plain']['endings']
        return [e.get('submitted_with_budget_left', 0), e.get('used_every_call', 0), e.get('time_limit', 0), e.get('other', 0)]
    W, H = 760, 330
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
           f'<rect width="{W}" height="{H}" fill="{SURF}"/>']
    rows_a = [('31B', where('31B')), ('E4B', where('E4B'))]
    rows_b = [('31B', how('31B')), ('E4B', how('E4B'))]
    stacked_panel(10, 22, 740, '(a) What the failed patch touched', rows_a,
                  [('every main file of the reference fix', C[0]), ('some of its main files', C[1]),
                   ('only other files', C[2]), ('no patch', C[3])], out)
    stacked_panel(10, 185, 740, '(b) How the failed run ended', rows_b,
                  [('submitted with calls and time left', C[0]), ('used all 28 counted tool calls', C[1]),
                   ('time limit (8 min)', C[2]), ('other', C[3])], out)
    out.append('</svg>')
    Path(path).write_text('\n'.join(out), encoding='utf-8')


BOARD = [  # (group, label, public, private); scores read from the competition's submission list on 2026-12-03
    ('Plain notebook, same files', 'fit, Oct 7 (first pick)', 0.22, 0.13),
    ('Plain notebook, same files', 'fit, Oct 7 (second pick)', 0.17, 0.10),
    ('Plain notebook, same files', 'fit, Oct 16', 0.15, 0.13),
    ('Plain notebook, same files', 'fit, Nov 29', 0.17, 0.17),
    ('Notebook changes', 'fx5: no graph tools', 0.13, 0.18),
    ('Notebook changes', 'fx5 again, same files', 0.13, 0.17),
    ('Notebook changes', 'fit2: six sentences of advice', 0.12, 0.12),
    ('Notebook changes', 'fit6: 6 minutes', 0.10, 0.12),
    ('Notebook changes', 'fit10: 10 minutes', 0.12, 0.15),
    ('Notebook + adapter', 'p31a (SFT, 81 own runs)', 0.17, 0.18),
    ('Notebook + adapter', 'e31a (SFT, 453 own runs), 7 min', 0.15, 0.15),
    ('Notebook + adapter', 'e31a, 8 min', 0.17, 0.15),
    ('Our controller agent', 'kit, no thinking', 0.12, 0.06),
    ('Our controller agent', 'kit, thinking', 0.13, 0.08),
    ('Our controller agent', 'kit, thinking, again', 0.12, 0.12),
    ('Our controller agent', 'think8: notebook limits', 0.13, 0.08),
    ('Gemma 4 E4B', 'fit on E4B', 0.05, 0.03),
    ('Gemma 4 E4B', 'four attempts, overlap pick', 0.01, 0.01),
]


def fig2(path):
    W = 760
    left, right, top, row_h = 250, 720, 46, 17
    groups = []
    for g, *_ in BOARD:
        if g not in groups:
            groups.append(g)
    H = top + len(BOARD) * row_h + len(groups) * 23 + 50
    xmax = 0.25
    X = lambda v: left + (right - left) * v / xmax
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
           f'<rect width="{W}" height="{H}" fill="{SURF}"/>']
    # legend
    out.append(f'<circle cx="{left + 4}" cy="16" r="5" fill="{C[0]}"/>')
    out.append(text(left + 14, 20, 'public board (about 58 tasks)', 10.5))
    out.append(f'<circle cx="{left + 214}" cy="16" r="5" fill="{C[1]}"/>')
    out.append(text(left + 224, 20, 'private board (the other half of the hidden tasks)', 10.5))
    y = top
    grid_top = y - 6
    for gname in groups:
        out.append(text(10, y + 8, gname, 10.5, weight='bold'))
        y += 20
        for g, label, pub, prv in BOARD:
            if g != gname:
                continue
            out.append(text(24, y + 4, label, 10, color=INK))
            lo, hi = sorted((pub, prv))
            out.append(f'<line x1="{X(lo):.1f}" y1="{y}" x2="{X(hi):.1f}" y2="{y}" stroke="#9c9c9c" stroke-width="2"/>')
            if pub == prv:
                out.append(f'<circle cx="{X(pub):.1f}" cy="{y}" r="5" fill="{C[0]}" stroke="{SURF}" stroke-width="2"/>')
                out.append(f'<circle cx="{X(prv):.1f}" cy="{y}" r="5" fill="none" stroke="{C[1]}" stroke-width="2"/>')
            else:
                out.append(f'<circle cx="{X(pub):.1f}" cy="{y}" r="5" fill="{C[0]}" stroke="{SURF}" stroke-width="2"/>')
                out.append(f'<circle cx="{X(prv):.1f}" cy="{y}" r="5" fill="{C[1]}" stroke="{SURF}" stroke-width="2"/>')
            y += row_h
        y += 3
    grid_bot = y
    for v in (0, 0.05, 0.10, 0.15, 0.20, 0.25):
        out.insert(2, f'<line x1="{X(v):.1f}" y1="{grid_top}" x2="{X(v):.1f}" y2="{grid_bot}" stroke="{GRID}" stroke-width="1"/>')
        out.append(text(X(v), grid_bot + 16, f'{v:.2f}', 10, 'middle', INK2))
    out.append(text((left + right) / 2, grid_bot + 32, 'score (share of tasks resolved)', 10.5, 'middle', INK2))
    out.append('</svg>')
    Path(path).write_text('\n'.join(out), encoding='utf-8')


if __name__ == '__main__':
    nums = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    outdir = Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    fig1(nums, outdir / 'fig1_failed_runs.svg')
    fig2(outdir / 'fig2_board.svg')
    print('written', outdir)

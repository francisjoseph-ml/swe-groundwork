"""Build the paper: Markdown -> HTML -> PDF (headless Chromium or Edge).

Usage:  python build_paper.py PATH_TO_DATASET [--browser PATH]

Fills Appendix A from PATH_TO_DATASET/experiments/experiments.jsonl, so the appendix always equals the released table.
Needs the `markdown` package and a Chromium-based browser for the PDF step.
"""
import argparse
import html as H
import json
import re
import shutil
import subprocess
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
SRC = HERE / 'the_right_file_the_wrong_fix.md'
OUT_HTML = HERE / 'the_right_file_the_wrong_fix.html'
OUT_PDF = HERE / 'the_right_file_the_wrong_fix.pdf'
TITLE = 'The Right File, the Wrong Fix'
SUBTITLE = 'An open record of 14,182 coding-agent runs from the Gemma 4 Developer Agent competition, and what did not help'
AUTHOR = 'Francis Joseph'
AFFIL = 'Independent researcher'
VENUE = 'Preprint &nbsp;|&nbsp; December 2026'
KEYWORDS = 'coding agents; software engineering; failure analysis; open data; negative results; fine-tuning; evaluation noise; Gemma 4'
RUNNING = 'THE RIGHT FILE, THE WRONG FIX'

CSS = r"""
@page { size: A4; margin: 21mm 22mm 21mm 22mm;
  @top-left { content: "%(running)s"; font-family: 'Times New Roman', serif; font-size: 7.5pt; font-weight: bold;
              letter-spacing: 0.06em; vertical-align: bottom; padding-bottom: 3mm; }
  @top-right { content: "PREPRINT"; font-family: 'Times New Roman', serif; font-size: 7.5pt; font-style: italic;
               vertical-align: bottom; padding-bottom: 3mm; }
  @bottom-center { content: counter(page); font-family: 'Times New Roman', serif; font-size: 9.5pt; } }
@page :first { @top-left { content: none; } @top-right { content: none; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: 'Times New Roman', Times, serif; font-size: 10.5pt; line-height: 1.36; color: #000;
       background: #fff; margin: 0; text-align: justify; hyphens: auto; }
.rule-thick { border-top: 2.6pt solid #000; margin: 2mm 0 7mm; }
.rule-thin { border-top: 0.7pt solid #000; margin: 5mm 6mm 5mm; }
h1.title { font-size: 22pt; line-height: 1.18; text-align: center; margin: 0 0 4mm; font-weight: bold; }
p.subtitle { text-align: center; font-style: italic; font-size: 11.5pt; margin: 0; color: #111; }
p.author { text-align: center; font-size: 13pt; margin: 0 0 1mm; }
p.affil, p.venue { text-align: center; font-size: 10pt; margin: 0 0 1.2mm; color: #222; }
p.venue { margin-bottom: 6mm; }
h2 { font-size: 12.5pt; margin: 14pt 0 5pt; font-weight: bold; text-align: left; break-after: avoid; }
h2.abstract { text-align: center; font-size: 12pt; margin-top: 2mm; }
div.abstract p { font-size: 9.8pt; margin: 0 7mm 3mm; text-indent: 0; }
p.keywords { font-size: 9pt; margin: 0 7mm 4mm; text-indent: 0; }
p { margin: 0 0 5pt; orphans: 3; widows: 3; }
p + p { text-indent: 1.4em; }
p.subtitle, p.author, p.affil, p.venue { text-indent: 0; }
p.runin { text-indent: 0; margin-top: 3pt; }
p.tcap, figcaption { font-size: 9pt; text-indent: 0; text-align: left; line-height: 1.3; }
p.tcap { margin: 9pt 0 3pt; break-after: avoid; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.8pt; }
table { border-collapse: collapse; width: 100%%; margin: 0 0 9pt; font-size: 8.8pt; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
thead tr { border-top: 1.2pt solid #000; border-bottom: 0.6pt solid #000; }
tbody tr:last-child { border-bottom: 1.2pt solid #000; }
th { font-weight: bold; text-align: left; padding: 2.5pt 7pt; }
td { padding: 2pt 7pt; vertical-align: top; text-align: left; }
table.appendix { font-size: 7.6pt; }
table.appendix td, table.appendix th { padding: 1.2pt 5pt; }
figure { margin: 9pt 0 10pt; break-inside: avoid; text-align: center; }
figure img { max-width: 100%%; }
figcaption { margin-top: 3pt; }
ol, ul { margin: 2pt 0 6pt 1.2em; padding-left: 1em; }
li { margin-bottom: 2pt; text-indent: 0; }
div.refs p { font-size: 8.7pt; text-indent: -1.6em; padding-left: 1.6em; margin: 0 0 2.2pt; text-align: left; }
div.refs p + p { text-indent: -1.6em; }
strong { font-weight: bold; }
""" % {'running': RUNNING}


def appendix_table(data_dir: Path) -> str:
    rows = [json.loads(l) for l in (data_dir / 'experiments' / 'experiments.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    out = ['<table class="appendix"><thead><tr><th>Experiment</th><th>Model</th><th>Place</th><th>Idea</th><th>Result</th>'
           '<th>Compared with</th><th>Bar</th><th>Verdict</th></tr></thead><tbody>']
    for r in rows:
        cells = [r['id'], r['model'], r['where'], r['idea'], r['result'], r.get('compared') or '-', r.get('bar') or '-', r['verdict']]
        out.append('<tr>' + ''.join(f'<td>{H.escape(str(c))}</td>' for c in cells) + '</tr>')
    out.append('</tbody></table>')
    return '\n'.join(out), len(rows)


def build(data_dir: Path, browser: str | None):
    md = SRC.read_text(encoding='utf-8')
    body, refs_and_appx = md.split('## References')
    refs, appx = refs_and_appx.split('## Appendix A', 1)
    table, n = appendix_table(data_dir)
    assert n == 64, n
    body = body.replace('## Abstract', '## Abstract {: .abstract }')
    html = markdown.markdown(body, extensions=['tables', 'attr_list', 'smarty'])
    html = re.sub(r'(<h2 class="abstract">Abstract</h2>)(.*?)(?=<h2)', lambda m: m.group(1) + '<div class="abstract">' + m.group(2) +
                  f'<p class="keywords"><b>Keywords:</b> {KEYWORDS}</p></div>', html, count=1, flags=re.S)
    html = re.sub(r'<p><strong>(Table \d+\.)</strong>', r'<p class="tcap"><strong>\1</strong>', html)
    html = html.replace('<p><strong>', '<p class="runin"><strong>').replace('<p><em>', '<p class="runin"><em>')
    ref_html = markdown.markdown(refs, extensions=['smarty'])
    appx_html = markdown.markdown('## Appendix A' + appx.replace('<!-- APPENDIX_A -->', ''), extensions=['smarty'])
    head = (f'<div class="rule-thick"></div><h1 class="title">{TITLE}</h1><p class="subtitle">{SUBTITLE}</p>'
            f'<div class="rule-thin"></div><p class="author">{AUTHOR}</p><p class="affil">{AFFIL}</p><p class="venue">{VENUE}</p>')
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{TITLE}</title><style>{CSS}</style></head>'
            f'<body>{head}{html}<h2>References</h2><div class="refs">{ref_html}</div>{appx_html}{table}</body></html>')
    OUT_HTML.write_text(page, encoding='utf-8')
    exe = browser or shutil.which('msedge') or shutil.which('chromium') or shutil.which('google-chrome') or \
        r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
    subprocess.run([exe, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--virtual-time-budget=5000',
                    f'--print-to-pdf={OUT_PDF}', OUT_HTML.as_uri()], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=240)
    pages = len(re.findall(rb'/Type\s*/Page[^s]', OUT_PDF.read_bytes()))
    print('pdf', OUT_PDF.name, pages, 'pages', OUT_PDF.stat().st_size, 'bytes')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--browser')
    a = ap.parse_args()
    build(Path(a.data), a.browser)

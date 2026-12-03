# SWE-Groundwork

Code and paper for **SWE-Groundwork: 14,182 coding-agent runs, with the tasks and tools behind them**, recorded during Kaggle's
"The Gemma 4 Developer Agent Competition" (2026). 5,114 runs solved their task and 9,068 failed; the failures are kept on purpose.

- **Dataset** (runs, tasks, training sets, experiments): https://huggingface.co/datasets/francisjoseph-ml/swe-groundwork
- **Paper:** *The Right File, the Wrong Fix* ([PDF](paper/the_right_file_the_wrong_fix.pdf), [Markdown source](paper/the_right_file_the_wrong_fix.md))

## The paper in four lines

1. In failed runs of the plain agent, the patch touches at least one main file of the real fix in 73.9% (Gemma 4 31B) and 76.4% (Gemma 4 E4B) of cases: the agent finds the place and writes the wrong fix.
2. Most failed runs end with the agent's own submission while budget is left: 61.8% for 31B, 98.1% for E4B.
3. 18 LoRA adapters (mostly SFT, DPO and KTO) and 32 changes to the agent were each judged against a bar set before the run. None was shown better than the unchanged public notebook.
4. Identical files scored 0.15 to 0.22 on the public board and 0.10 to 0.17 on the private board, so single scores could not show small gains.

## What is here

| Path | What it is |
|---|---|
| `paper/` | The paper (Markdown, HTML, PDF) and the scripts that rebuild it from the dataset: `paper_numbers.py` (every number taken from the runs), `make_figures.py`, `build_paper.py` |
| `checks/` | The five checks: loops, turn starts and remembered fixes in training data (`check_sequences.py`), the first token of a served adapter (`check_first_token.py`), reference fix passes and empty patch fails (`check_reference.py`) |
| `tools/` | The recording proxy, the trainers (SFT, DPO, KTO) and the task miner (see `tools/TOOLS.md`) |
| `build_sequences.py` | Training sequences from the recorded token ids |
| `LICENSE`, `NOTICE` | Apache-2.0 for this work; what others wrote keeps its licence |

## Reproduce the paper's numbers

```bash
pip install huggingface_hub pyarrow markdown
hf download francisjoseph-ml/swe-groundwork --repo-type dataset --local-dir data
python paper/paper_numbers.py data --json numbers.json
python paper/make_figures.py numbers.json paper/figures
python paper/build_paper.py data          # needs a Chromium-based browser for the PDF
```

Board scores and results measured in Kaggle's harness are not in the rows; they come from `experiments/experiments.jsonl` in the dataset and from Table 3 of the paper.

## Licence

Apache-2.0 (see `LICENSE` and `NOTICE`). The `tools/` trainers were copied from the working code, not run from this folder.

## Citation

```bibtex
@misc{joseph2026rightfile,
  title        = {The Right File, the Wrong Fix: An Open Record of 14,182 Coding-Agent Runs from the Gemma 4 Developer Agent Competition, and What Did Not Help},
  author       = {Joseph, Francis},
  year         = {2026},
  howpublished = {\url{https://github.com/francisjoseph-ml/swe-groundwork}}
}
```

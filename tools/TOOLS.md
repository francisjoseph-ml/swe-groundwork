# Tools

Copies of what we used, one flat folder, run from inside it. They are working scripts, not a package: read the docstring of each before use. Pipeline: `../build_sequences.py` -> `to_trainer.py` -> a trainer; check the data with `../checks/` first.

- `record_proxy.py`: Records every model call between an agent and a vLLM server (with token ids) and can hold replies to a given pace.
- `gpu_train.py`: QLoRA training on exact token sequences (SFT), with chunked attention checks and resume.
- `dpo_core.py`: The arithmetic of DPO on whole trajectories.
- `dpo_train.py`: DPO training with a held-out pair check at the end.
- `kto_core.py`: The arithmetic of KTO on whole trajectories.
- `kto_train.py`: KTO training with checks during the run and stop rules.
- `r3_select.py`: Selects tasks from public sets (duplicates, leaks, size bands).
- `r3_gitlog.py`: Mines tasks from the git history of a repository: a commit that changes source and tests.
- `to_trainer.py`: From build_sequences.py's output to the trainers' input files.

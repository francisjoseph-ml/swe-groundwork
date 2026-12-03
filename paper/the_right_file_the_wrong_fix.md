## Abstract

Coding agents are usually reported by one number, the share of tasks they resolve. We release and study the runs behind such a number. SWE-Groundwork holds 14,182 complete runs of one agent harness on real Python issues, recorded during Kaggle's Gemma 4 Developer Agent competition: 6,146 by Gemma 4 31B and 6,620 by Gemma 4 E4B, both in 4-bit checkpoints and with the exact token ids they generated, and 1,416 by a stronger teacher model. 5,114 runs resolved their task and 9,068 did not; every failed run is kept. In the failed runs of the unchanged 31B agent, 73.9% edited at least one main file of the reference fix and 52.1% edited all of them; 61.8% ended with the agent submitting while it still had tool calls and time left, and 28.9% after it had used its whole call budget. The smaller model fails in the same place, sooner: 98.1% of its failed runs submit with budget left, after a median of 8 tool calls. These numbers replicate, for small open models under an 8-minute limit, what has been reported for frontier agents: the bug is usually found, and the fix is wrong. We then report what did not change this: 19 LoRA adapters, most trained with SFT, DPO or KTO, and 32 measured changes to the agent's design, prompt, tools, limits and sampling, each judged against a bar written before the run. None was shown better than the unchanged public notebook. The competition's own scores show why single measurements could not settle it: identical files scored 0.15 to 0.22 on the public board and 0.10 to 0.17 on the private board, and across the twelve submissions built on that notebook the public and private scores were uncorrelated (r = 0.00, n = 12). We release the runs, 1,014 validated tasks, the training sets, 64 experiments with their bars, and the checks we built after each failure.

## 1 Introduction

A resolve rate says how often an agent wins and nothing about how it loses. Two agents with the same rate can fail in different places: one never finds the code that needs to change, another finds it and writes the wrong change, a third runs out of time. Which of these dominates decides what is worth building next (better search, better editing, more budget, or training), yet most published agent results report only the rate, and most released trajectories come from frontier models with generous budgets.

This paper reports the other side for small open models under tight limits. The setting is Kaggle's Gemma 4 Developer Agent competition [30]. Every main-track entry runs the organisers' harness with the same 4-bit Gemma 4 31B checkpoint on four NVIDIA L4 GPUs, and the public notebook that became our baseline [31] gives the agent 28 counted tool calls and 8 minutes per task. Over eight weeks we tried to improve that agent and failed. To measure our changes we ran the organisers' evaluator, in Kaggle's own container image and with the exact checkpoint, on public tasks, recorded every model call, and kept every run. The result is a record of 14,182 runs, most of them failures, which we release as SWE-Groundwork.

We report three findings.

1. **Failed runs mostly reach the right code** (Section 4). In 73.9% of failed 31B runs the final patch edits at least one main file of the reference fix, and in 52.1% it edits all of them. The run then ends with a patch that the hidden tests reject. Six in ten failed runs end with the agent's own submission while budget remains, after as many tool calls as a solved run (median 16). This agrees with recent trajectory studies of frontier agents [11, 13], and extends the finding to a 4-bit 31B model and to a model with about 4.5 billion effective parameters.
2. **Nothing we changed or trained was shown to help** (Sections 6 to 8). Nineteen adapters and 32 measured agent changes never beat the plain notebook by more than our measurement noise. We report each with its bar, its control and the place it was measured, and the failures that no aggregate check of the training data revealed (Section 9).
3. **The competition's scores could not have shown a small gain** (Section 5). Identical files moved by up to 0.07 on each half of the hidden set; the public and private scores of our notebook-based submissions were unrelated; the two submissions we chose by public score scored 0.13 and 0.10 on the private board, while seven of our other notebook-based submissions scored 0.15 to 0.18 there.

**Contributions.** (i) An open dataset of 14,182 agent runs, solved and failed, with full conversations, exact completion token ids for the Gemma models, labels for where each failed patch landed and how each run ended, and 1,014 tasks validated three times in Kaggle's container image. (ii) A failure anatomy of two small open models under a fixed budget, computed by a script that ships with the data. (iii) A set of negative results with pre-set bars, controls and places of measurement. (iv) The checks we built after each silent failure, and a public record of the errors in our own earlier report [33].

What we do not claim: that any method we tried cannot work at larger scale, that our lab ranks agents as the competition's scorer would, or that our findings carry to other harnesses, languages or models without being measured there.

## 2 Setting

**The competition.** An entry is a small bundle for a fixed harness: prompts, a selection of tools, sampling settings, per-task limits, optional sub-agents and an optional LoRA adapter [30]. The harness (`swegemma`, on Google's Agent Development Kit) gives the agent tools to read, write and edit files, run shell commands, query a code graph and submit a patch. The model is Gemma 4 31B, instruction-tuned and quantisation-aware trained [29], served by vLLM with 4-bit weights on four NVIDIA L4 GPUs. The hidden test set holds about 120 issues from private repositories, each checked to be solvable by a frontier model, split evenly between a public and a private leaderboard; a whole submission must finish within one 12-hour session. A score is the share of tasks whose hidden tests pass after the agent's patch. Participants inferred from score truncation that the public board holds 58 tasks; every public score of ours is consistent with that. Teams pick two submissions, and the private board alone decides the ranking.

**The agent.** All Gemma runs use one agent, the public notebook "Gemma 4 Agent: Budget-Fit Single Agent" by W. E. Henao [31] (called *fit* below), unchanged unless an experiment says otherwise. Its limits are 28 counted tool calls, 80 model turns, 240 seconds per shell command and 8 minutes per task; `submit_patch` and `get_status` do not count against the 28. Its tools are `run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch` and three code-graph tools. The harness asks for at most 4,096 thinking tokens per call, and in the organisers' published configuration, once a prompt passes 14,336 tokens, it summarises the older part of the conversation and continues from the summary. When the counted calls are used up, further counted calls are refused and the loop ends after the current turn; the agent can still submit within that turn.

**Three places of measurement.** We distinguish them throughout and never mix their numbers. The *board* is the competition's leaderboard on hidden tasks (one score per submission, at most one submission a day). The *Kaggle harness* is the organisers' evaluator run in a Kaggle notebook, with the exact model, on public tasks. The *lab* is the same evaluator on our own GPUs, in Kaggle's container image with an identical package list and the exact checkpoint, with a recording proxy between agent and model. The lab differs from the scorer in four known ways: our own model server, several runs in parallel on one server, replies held back to the competition's measured speed rather than produced at it, and network access inside the sandbox (two released runs used it). We use the lab to count behaviour, not to rank agents.

## 3 The record

**Tasks.** A task is a repository at a base commit, an issue text, a reference fix and hidden tests. The runs cover 2,285 tasks: 2,046 public tasks from SWE-rebench [7] and from a public Kaggle set by Mobassir [32] (released as 2,047 ids with their sources), and 239 of the 1,014 tasks we mined from the histories of 341 permissively licensed repositories. All 1,014 mined tasks are released in full, so 775 of them have no runs yet. A task enters a run set only if, in Kaggle's image, the reference fix passes the hidden tests and the empty patch fails them, in each of three independent checks; all 1,014 own tasks passed every check (1,012 in three of three, 2 in six of six). We adopted this rule after finding that 9 of 37 failures of the plain agent on one early set were our lab's fault (packages Kaggle has and our image lacked), and the rule was costly: of 100 public candidate tasks we sampled, only 19 were valid in Kaggle's image. Tasks of the competition and runs on its repositories were excluded from the release.

**What a run keeps.** The conversation as the model saw it, segment by segment across summaries; the model's thinking; every tool call and reply; the final patch, byte for byte; the last 20,000 characters of the hidden tests' output; per-call timing and token counts; and, for the Gemma models, the token ids of every completion. The organisers' tool descriptions and task rules state no licence, so they are replaced by a hash and a pointer; for the same reason only completion token ids are released, not prompt ids. Email addresses, lab paths and host names were replaced. We tested each cleaning step with planted strings before trusting it: the first version of our secret scanner missed 42 of 101 planted strings (in JSON a line break is the two characters `\n`, so a key at the start of a line had no word boundary), the fixed scanner caught 107 of 107, and the run cleaner caught 109 of 109 planted secrets and private strings.

**Labels.** Each run carries labels computed from its own record. *Main files* of a reference fix are its changed files other than `__init__.py`, documentation, changelogs, tests and packaging files; when a fix has only such files, all of them count. For each failed run we record how many main files the patch touches (`reference_files_edited`), whether the agent called `submit_patch`, how the run ended, the call of its first source edit, refused and repeated calls, summaries, scratch scripts left in the patch, and whether a thought matches a word pattern for recalling the upstream fix. A field guide ships with the data.

**Table 1.** The runs in the release. Solve rates count only runs of the plain agent on task sets that were not chosen by earlier results; the three sets ran different tasks under different conditions and are not comparable.

| Set | Runs | Solved | Failed | Tasks | Repositories | Recorded (2026) | Plain solve rate |
|---|---|---|---|---|---|---|---|
| Gemma 4 31B (4-bit) | 6,146 | 2,404 | 3,742 | 2,157 | 693 | Nov 13 to 23 | 1,978 / 5,192 (38.1%) |
| Gemma 4 E4B (4-bit) | 6,620 | 1,764 | 4,856 | 1,336 | 452 | Nov 14 to 30 | 1,186 / 4,598 (25.8%) |
| DeepSeek V4.1 Flash (teacher) | 1,416 | 946 | 470 | 246 | 20 | Nov 10 | 648 / 1,021 (63.5%) |
| All | 14,182 | 5,114 | 9,068 | 2,285 distinct | 693 distinct | | |

The two Gemma sets hold 193.1 million tokens of conversation when every message is counted once (106.9 million for 31B, 86.2 million for E4B); the models generated 90.0 million tokens over all calls. Solved runs cover 972 distinct tasks for 31B and 515 for E4B; on 287 tasks (31B) and 288 (E4B) the plain agent both resolved and failed the same task, which gives natural pairs for preference training. The teacher ran through an API with a 16-minute limit and used $31.44 of API credit; its tests ran before our lab used Kaggle's image, and it has no token ids. The release also contains the training data of every adapter trained on Gemma's own runs (Sections 7 and 8), as recipes that point to runs and calls, and the 64 experiments of Appendix A.

## 4 Where failed runs fail

**Table 2.** Failed runs of the plain agent, by what the final patch touched and how the run ended (lab). Each block sums to 100%.

| | 31B (3,214 failed) | E4B (3,412 failed) |
|---|---|---|
| *What the patch touched* | | |
| Every main file of the reference fix | 1,675 (52.1%) | 2,129 (62.4%) |
| Some but not all of its main files | 701 (21.8%) | 478 (14.0%) |
| Only other files | 581 (18.1%) | 595 (17.4%) |
| No patch, or a patch that did not apply | 257 (8.0%) | 210 (6.2%) |
| *How the run ended* | | |
| Submitted with calls and time left | 1,986 (61.8%) | 3,348 (98.1%) |
| Used all 28 counted tool calls | 928 (28.9%) | 34 (1.0%) |
| Time limit (8 minutes) | 294 (9.1%) | 27 (0.8%) |
| Other (turn limit, patch errors) | 6 (0.2%) | 3 (0.1%) |

<figure><img src="figures/fig1_failed_runs.svg" alt="Figure 1"><figcaption><b>Figure 1.</b> Failed runs of the plain agent (Table 2). (a) Most failed patches touch the files of the reference fix; half touch all of them. (b) Most failed runs end with the agent's own submission while budget remains; for E4B nearly all do.</figcaption></figure>

**The common failure is the fix, not the search.** In three of four failed 31B runs the agent changed a file that the real fix changes, and in half it changed every such file, then submitted a patch the tests rejected. E4B shows the same picture (76.4% and 62.4%). About one failed run in four never touched a main file of the fix (26.1% for 31B, 23.6% for E4B, including runs without a patch). File-level agreement is a coarse measure (a patch can touch the right file and miss the right function), so these shares are an upper bound on correct localisation; but they bound the other side too: at most about a quarter of failures can be blamed on not reaching the right file. The teacher, a stronger model with twice the time, fails the same way more often (89.8% and 71.8% of its 373 failed plain runs).

**The agent stops by itself, with budget left.** 61.8% of failed 31B runs end with the agent's own submission while calls and time remain. These runs look like solved runs from the outside: a median of 16 tool calls and 192 seconds, against 16 calls and 170 seconds for solved runs. Another 28.9% use all 28 counted calls first and then submit or are cut; time ends only 9.1%. The E4B agent fails faster: 98.1% of its failed runs submit with budget left, after a median of 8 tool calls and 91 seconds. Our release labels the 914 31B runs that used every call and then submitted as `stopped_by_itself`, because the harness reported no limit; anyone counting "stopped by itself" from that label alone should compare `tool_calls` with the cap, as Table 2 does; the label alone gives 90.2%.

**Relation to prior work.** Majgaonkar et al. found that 72 to 81% of failed trajectories of OpenHands, SWE-agent and Prometheus on SWE-bench identify the problematic files [11]; Kim et al. found that 60 to 69% of failures of capable models on SWE-agent and OpenHands reach and edit the correct functions yet produce incorrect patches [13]. Our file-level shares (73.9% and 76.4%) fall in the same range for small 4-bit models under an 8-minute limit, on tasks from 645 repositories. That the pattern holds from frontier models down to a model with about 4.5 billion effective parameters suggests that, in this harness, the place to look for gains is the step from the right file to the right change.

**Three ceilings we measured before building anything.**

*Broken edit calls.* 22% of the 31B's `edit_file` calls lose a required parameter and are refused (a count over 3,731 recorded runs). Failed runs that end on a broken edit the agent never repaired are 4.3% of all runs, so a perfect edit tool could recover at most a few points.

*A second attempt.* On 1,711 tasks with two independent plain attempts in the release, one attempt resolves 38.7% and at least one of the two resolves 44.4%; the attempts disagree on 194 tasks. A perfect pick between two attempts is therefore worth about six points. The best selector we built without access to the hidden tests, measured offline on 1,586 tasks of our earlier records (41.9% for one attempt, 47.1% for a perfect pick), reached 43.2 to 43.4%: about a quarter of the available gain.

*Lost context.* 77.3% of failed 31B runs were summarised at least once, and offline 84% of failed runs lost the task text from their context after a summary. Since models also use long contexts unevenly [28], we tested keeping the task text at the end of the system prompt; it gave 18 of 52 in the Kaggle harness, against 21 and 20 for the plain agent (bar: 25).

## 5 What the board could and could not show

**Table 3.** All our submissions with their public and private scores, read from the competition's submission list after the close. The public board holds about 58 tasks, so one task is about 0.017.

| Submission | Date (2026) | Public | Private |
|---|---|---|---|
| fit, unchanged (our first final pick) | Oct 7 | 0.22 | 0.13 |
| fit, same files (our second final pick) | Oct 7 | 0.17 | 0.10 |
| fit, same files, verified against the first | Oct 16 | 0.15 | 0.13 |
| fit, same files | Nov 29 | 0.17 | 0.17 |
| fx5: fit without the three code-graph tools | Oct 14 | 0.13 | 0.18 |
| fx5, same files | Oct 15 | 0.13 | 0.17 |
| fit2: fit plus six sentences of advice | Oct 6 | 0.12 | 0.12 |
| fit6: fit with 6 minutes | Oct 8 | 0.10 | 0.12 |
| fit10: fit with 10 minutes | Nov 6 | 0.12 | 0.15 |
| fit + adapter p31a (7 minutes) | Nov 20 | 0.17 | 0.18 |
| fit + adapter e31a (7 minutes) | Nov 22 | 0.15 | 0.15 |
| fit + adapter e31a (8 minutes) | Nov 23 | 0.17 | 0.15 |
| kit: our controller-script agent, no thinking | Oct 3 | 0.12 | 0.06 |
| kit with thinking | Oct 4 | 0.13 | 0.08 |
| kit with thinking, same files | Oct 5 | 0.12 | 0.12 |
| think8: kit with fit's limits | Oct 10 | 0.13 | 0.08 |
| fx11: fit with a 1,024-token thinking budget | Oct 21 | no score (the scorer's run failed) | |
| iso1: fit with an explorer sub-agent | Nov 7 | no score (error, cause unknown) | |
| fit on Gemma 4 E4B (small-model track) | Nov 14 | 0.05 | 0.03 |
| E4B, up to four attempts and an overlap pick | Nov 26 | 0.01 | 0.01 |

<figure><img src="figures/fig2_board.svg" alt="Figure 2"><figcaption><b>Figure 2.</b> Public and private scores of every scored submission (Table 3). Identical files spread across about four tasks on each half; the order of the notebook-based submissions on the public board does not survive on the private board.</figcaption></figure>

**Identical files.** The four submissions of the unchanged notebook scored 0.22, 0.17, 0.15 and 0.17 on the public board and 0.13, 0.10, 0.13 and 0.17 on the private board. On each half the spread is about four tasks. Mobassir estimated the standard deviation of one draw of identical files at 1.53 tasks [32], and our largest paired lab comparison (E4B, 141 tasks with four runs per arm, one server, one session) gave a standard deviation of 10.3 tasks for the difference of two arms' totals over 564 runs each. Every change we tried was expected to move a score by a few tasks at most.

**Choosing on the public score selected luck.** We chose our two final submissions by their public scores, 0.22 and 0.17. On the private board they scored 0.13 and 0.10, the first equal to the private mean of the four identical submissions (0.1325) and the second the lowest of them. Picking the highest of several noisy draws picks the luckiest one, and the excess does not carry to new tasks [21, 22]. Two submissions we did not pick scored 0.18 on the private board: p31a, which scored 0.17 public, and fx5, which scored 0.13 public.

**The two halves disagree on order.** Across the twelve submissions built on the notebook (the first twelve rows of Table 3), the public and private scores are uncorrelated (Pearson r = 0.00, Spearman 0.13; n = 12, so the estimate is wide). The public board ranks the plain notebook above fx5 (0.15 to 0.22 against 0.13 twice); the private board ranks fx5 above it (0.17 and 0.18 against 0.10 to 0.17). Over both halves together, about 116 tasks, the two are level: public plus private score averages 0.31 for the notebook and 0.305 for fx5, about 18 tasks each. The board did separate one thing: our controller-script agent (kit) was below the notebook family on both halves (public mean 0.125 against 0.150; private 0.085 against 0.146), the only difference between 31B agents in our record large enough to see in single draws.

This is not a claim that the board was uninformative or unfair. It is a statement about resolution: with about 58 tasks per half and an agent whose runs vary from draw to draw, a single score cannot rank agents whose true difference is a few tasks, and every change we made was of that size. Roelofs et al. found little adaptive overfitting across more than one hundred Kaggle competitions [22]; those were classification competitions, whereas here each half is about 58 agent tasks and the agent's own sampling adds variance even on fixed tasks. Mobassir reached the same conclusion from power calculations in this competition [32].

## 6 Changing the agent

Before and alongside training we measured 25 changes or alternatives to the 31B agent and 7 for E4B (Appendix A). Each was measured against a control fixed before the run, in most cases the unchanged notebook, first in the Kaggle harness, bench or lab on public tasks and, for the most promising, on the board. None was shown better. The informative results are about mechanism.

**Advice in the prompt is not followed.** fit2 added six sentences of advice; one told the agent to run `git status` after a context summary, and it did so 0 times in 26 occasions. fit2 scored 0.12 public and 0.12 private.

**Format is copied, and copying it did not raise solves.** A worked example in the model's native call format cut broken edit calls to 0 or 1 per pass, but solves stayed at 9, 11 and 13 of 31 against 8 to 12 for plain (measured with the organisers' code and the model served through an API).

**More structure did not help.** A reviewer after the solver spent the clock and undid three correct patches (8 of 31 against 11 in the Kaggle harness). A judge with three parallel thinkers solved 9 of 39 against 7.33 for one thinker, a ratio of 1.23 against a bar of 1.5; 170 of its 234 answers hit a 6,000-token limit while thinking.

**More budget did not help, and less thinking hurt.** 32 calls instead of 28 gave 4 of 15 against 6 (the extra calls went to reading). Editing by scripts instead of the edit tool gave 8 of 30 against 13, with more timeouts. Thinking budgets of 1,024 and 2,048 tokens solved 9.0 and 9.0 per sample against 11.5 at 4,096 (bar: +4). Six and ten minutes instead of eight scored 0.10 and 0.12 public, 0.12 and 0.15 private. A retry at temperature 1.0 on failed tasks solved 7 of 65, against 5 for a plain retry (bar: 10 and twice the plain retry).

**A gain on public code did not carry to private code.** Our controller-script agent with thinking solved 11 of 31 public tasks against 6 for its first version in the Kaggle harness, and moved the public board by one task (0.12 to 0.13); on the private board the two scored 0.06 and 0.08 (0.12 for a second submission of the same files). We had called an earlier change an improvement on lab reasoning before the board disagreed; that is how we arrived at the measurement rules of Sections 2 and 5.

## 7 Fine-tuning that did not help

We trained LoRA adapters [23] with QLoRA [24] on a 4-bit base of the same model and served them on the competition's exact quantised checkpoint. The bar and the control of each run were written before it started; "plain" is the unchanged agent in the same place and session where possible.

**Table 4.** The 31B adapters (place in brackets; lab results on 105 or 52 held-out tasks from repositories never trained on).

| Adapter | Method and data | Result | Plain |
|---|---|---|---|
| g0-qv8 | SFT, 200 expert runs converted to the harness format | 3 of 16 (old lab) | 8 of 16 |
| g1-b18 | SFT, 120 runs of at most 18 calls | 5 of 20 (old lab) | 8 of 20 |
| v1, after one epoch | SFT, 288 audited teacher runs | 12 of 52, 21 looping runs (lab) | 15 of 52, 7 looping |
| v1b | SFT, the same data filtered against loops | 6 of 52 after one epoch, 1 of 52 after two (lab) | 15 of 52 |
| p31a | SFT, 81 of its own solved runs | 46 and 43 of 105 (lab); 18 and 20 of 52 (Kaggle harness); 0.17 public, 0.18 private | 38 and 46; 20 of 52 |
| e31a | SFT, 453 of its own solved runs | 43 and 43 of 105 at 7 min, 41 and 42 at 8 min (lab); board 0.15 (7 min) and 0.17 (8 min) public, 0.15 and 0.15 private | 42 and 43 |
| d31a | DPO, 118 pairs of its own runs (beta 0.1 on per-token mean scores, imitation weight 1.0) | 21 of 52 (Kaggle harness); 13 of 20 held-out pairs ranked right | 21 of 52 |
| d31a-v2 | DPO, 122 pairs (beta 3 on mean scores, imitation weight 0.1) | 10 of 20 held-out pairs | chance: 10 |
| kto1a | KTO, 866 of its own runs | stopped by its rule at step 8 of 54 | |
| kto1n | KTO with an imitation term | 10 of 20 held-out pairs at step 16 (bar 13) | chance: 10 |
| kto1x | KTO on the edit calls only | 8 of 20 held-out pairs at step 16 (bar 13) | chance: 10 |

**Own solved runs gave about plain; a stronger model's runs made it worse.** The adapters trained on the model's own solved runs (rejection-sampling fine-tuning, as in STaR [27]) ended level with plain: p31a passed its pre-set bar in the lab but within the noise, scored 18 and 20 of 52 against 20 in the Kaggle harness, and scored 0.17 public (inside the plain notebook's range) and 0.18 private (about one task above the plain notebook's best private score, and equal to the better of fx5's two); e31a doubled its time-limit cuts and runs without a patch, failing its damage limits. The adapters trained on a stronger model's runs learned that model's habits without its accuracy and lost to plain on held-out repositories (Section 9).

**Preference training learned nothing that held.** d31a matched plain in the Kaggle harness (21 of 52 each). It scored each run by the mean log-probability of its tokens, to avoid rewarding short failed runs, but kept beta at 0.1, a value suited to summed scores. Its margins stayed near 1e-4, so the preference term pulled about twenty times less than the imitation term, and the adapter mostly imitated the chosen runs. d31a-v2 used a beta suited to mean scores (3) and a small imitation weight (0.1), and ranked held-out pairs at chance. KTO [26] was stopped by its own rules before it learned a preference. These were single rounds on 118 to 122 pairs (DPO) and up to 866 runs (KTO). In the same competition Mobassir reported a pooled gain of 3.5 points (95% bootstrap CI +0.8 to +6.2) from on-policy trajectory DPO [25] with beta 0.1 and an imitation weight of 1 applied to summed token log-probabilities, trained on 295 pairs from 148 tasks and measured on two held-out sets of 197 and 100 tasks with two seeds each [32]. The gain was concentrated on tasks whose statement restates the fix (a consistent lead, not a proven effect); the larger holdout had been examined about 18 times during development, which biases it upward, as the author notes; and on the board it gave 9 and 9 tasks against 8 for its base, a difference inside the board's noise. It is a lead, not a gain confirmed on hidden tasks. Our d31a therefore did not test that recipe: it differed in the scale of its scores, and d31a-v2, which corrected the scale, differed in pair count, task mix and the absence of a split by statement type, any of which could hide a gain of that size. We report that our preference training did not help, not that preference training cannot.

## 8 The small model

Gemma 4 E4B, the competition's small-model track, ran the same agent: 0.05 public and 0.03 private on the board, and 17 of 105 on our held-out lab set. We tried more for it than for the 31B, and nothing held (bars of +4 of 105 unless noted).

**Prompts and sampling.** A reproduce-first prompt and an edit-discipline prompt both gave 13 of 105; temperature 0 gave 14 with the plain prompt and 19 with the edit-discipline prompt; a solver with a checker gave 18; plain gave 17.

**Adapters.** SFT on 71 of its own solved runs gave 16 (one epoch) and 17 (three epochs) against 18 and 17 to 18. An adapter trained on the 31B's solved runs copied the bigger model's long workflow without its accuracy: 17 of its 35 runs ended without a patch, its runs repeated a call back to back 420 times against 9 to 16 times in each plain pass over 105 tasks, and it was stopped at 2 of 35. A mix of its own solved runs and the 31B's shorter ones (b0) was stopped by its 16-task behaviour pilot, with 21 repeated calls against 1 for the base and no task solved by either. The largest test, on-policy SFT on 520 of its own solved runs (sft1), ran side by side with plain on 141 tasks four times each on one server: 184 against 190 of 564, with a bar of +18. A DPO adapter on 188 length-matched pairs (dpo1) ranked held-out pairs at chance (10 of 20) and tied sft1 on a separate set (94 of 240 each).

**A real bug whose repair changed nothing.** The E4B checkpoint copied lines wrongly in 25 of 40 checked copies. A weight repair at two adapter ranks brought that to 0, and the resolve rate did not move: 30 and 33 of 210 against 32 for plain.

**More attempts.** A coordinator that let the solver try up to four times in 4.75 minutes and picked a patch by overlap looked like 21 against 17 when its pick was simulated offline; in the lab it solved 13 and 14 of 105 against 12 and 15 for plain (the release keeps 96 runs of each pass, without runs whose model calls failed, of which 13 and 13 were solved), and it scored 0.01 on both boards. A toolbox agent written for E4B gave 57 of 396 against 65 in the Kaggle harness (bar: +9).

## 9 What broke silently, and the checks

Several adapters failed in ways that no aggregate count of their training data showed. Each is cheap to detect once known, and each check now ships with the release.

**Style, not content (v1).** The 288 teacher runs behind v1 passed every content audit, but 32% of the 1,588 trained calls carried a thought under 25 tokens, and 94% of the calls kept only as context had none, unlike Gemma's own runs. In the Kaggle harness the adapter cycled the same searches: 38 repeated identical messages on 10 tasks where the base had 1.

**One position emptied by a filter (v1b).** Filtering v1's data against loops left 30 trained answers that open a turn, 5 of them empty (v1 had 173, 7 empty). The adapter ended its turn at once in 46 of 52 runs. One request per task showed it: on three held-out tasks, the probability that its first token after the task was end-of-turn was 0.50 to 0.70, its most likely token, against about 0 for the base and 0.03 to 0.14 for v1.

**A template that differs from the model.** Re-rendering recorded runs with the model's chat template reproduces the recorded completion tokens in 1,275 of 1,376 calls for 31B and 749 of 788 for E4B (60 random runs each). The differences (argument order, calls the server's parser repaired, stop tokens) are what an adapter learns when trained on rendered text, so the release's sequence builder trains on recorded token ids instead.

**A loss term that drowned another (d31a)** and **a converter's artefacts (g0-qv8)**, which the adapter copied, complete the list.

**The five checks.** (1) *Loops*: count trained calls with short or no thoughts, chains of them, repeated calls and very wide searches. (2) *Turn starts*: count trained answers that open a turn and how many are empty. (3) *Recall*: flag thoughts that lean on the repository's history or the grader. (4) *First token*: ask the served adapter for its first token on a few tasks and compare the probability of an empty answer with the base. (5) *Reference*: in the image the agent will run in, the reference fix must pass and the empty patch must fail, repeatedly. Checks (1) to (3) run on the data in minutes; check (4) needs one request per task to a served adapter. Each answers a failure we paid for: (1) v1, (2) and (4) v1b, (3) the teacher data, (5) our early lab.

## 10 Contamination and the teacher

The repositories are public and the models have likely seen them. In 1,105 of the 1,416 teacher runs (78.0%) a thought matches our word pattern for recalling the upstream fix or talking about the grader ("upstream", "I recall", "hidden tests"), against 140 of 6,146 31B runs (2.3%) and 225 of 6,620 E4B runs (3.4%). The pattern is crude and we read only a sample, but the gap is large enough that a teacher's solves on public code should not be read as skill on unseen code, and that training on them can teach recall; this agrees with the leakage and memorisation effects reported for SWE-bench [17, 18]. In a 12-task screen of Gemma's failures, DeepSeek V4.1 Flash solved 4; the other teachers, including models four to five times dearer per token, solved 0 to 4.

## 11 Related work

**Benchmarks and agents.** SWE-bench made real issues with hidden tests the unit of evaluation for coding agents [1]; SWE-agent showed that the interface between model and repository changes results [2]; OpenHands provides an open agent platform [3]; Agentless reached competitive results with a fixed localise-repair-validate pipeline [4]. Our agent is closest to a single tool-using loop under a hard budget.

**Training data and environments.** SWE-Gym trained agents and verifiers on executable environments [5], SWE-smith scaled task synthesis [6], SWE-rebench built a pipeline for fresh, decontaminated tasks, which we use [7], and SWE-RL applied reinforcement learning to software evolution data [8]. Released trajectories that include failed runs exist, for example about 80,000 SWE-agent trajectories with their evaluation logs [9]. Our release differs in what it fixes and what it adds: two small open models in the exact quantised checkpoints of a competition scorer, one harness with hard limits, exact completion token ids, labels aligned with the reference fix, and the training sets and experiments that used them.

**Trajectory and failure studies.** Bouzenia and Pradel analysed thought-action-result trajectories of three agents [10]; Majgaonkar et al. compared success and failure trajectories and measured file-level localisation in failures [11]; Liu et al. built a taxonomy from 150 failed instances [12]; Kim et al. decomposed 16,758 trajectories into search, read and edit stages and found that most failures of capable models reach the right functions [13]; Al-Haque and Johnson related task structure to difficulty [14]; Cemri et al. studied why multi-agent systems fail [15]. Our failure anatomy confirms the localisation result of [11, 13] for small 4-bit models under tight limits and adds how runs end relative to their budget.

**Evaluation validity and noise.** Tests can accept incorrect patches [16, 17], models can recall benchmark repositories [18], and evaluation scores need error bars and paired comparisons [19, 20]. Reusing a holdout can be bounded [21], and Kaggle's classification competitions showed little adaptive overfitting [22]; our case is the small-test, high-variance end of that range.

## 12 Limitations

The record comes from our lab, not the competition's scorer, and from one agent design on Python repositories. The lab gave network access that the scorer does not, and ran several streams in parallel with replies paced to the scorer's speed. "Main file" is a file-level label: touching the right file is not the same as editing the right function, so the localisation shares are upper bounds. Solve rates are counted only on task sets not chosen by earlier results; sets chosen by earlier results are labelled and excluded. Solved runs are not clean: 510 of 2,404 solved 31B runs leave a scratch script in the patch. The teacher runs have no token ids and their tests ran before our lab used Kaggle's image. Several experiments ran once, and many lab comparisons have fewer than 105 tasks. A few experiment results in Appendix A were counted at the time on records that were cleaned later; where the released rows differ (the E4B multi-attempt passes and the repeated-call counts of one adapter), the paper says so and gives the released numbers. Our training ran on single GPUs on free cloud credit; the negative results say that these methods, at this scale and with these data, did not help, not that they cannot. The board data are twenty submissions of one team. Our earlier report of November 12, 2026 [33] contains two wrong sentences and five that were too strong; the list is released with the data.

## 13 Conclusion

Small open coding agents under a tight budget fail mostly after they have found the right code: they write the wrong change and submit it, usually with budget left. Changing the agent's prompt, tools, structure or limits did not change that, and neither did fine-tuning on its own or a stronger model's runs at our scale; several adapters broke in ways that only a check at one position or one token revealed. The competition's scores could not have told us otherwise, because identical files moved as much as our changes did. We release the record of both, the solved and the failed runs, with the tasks, training sets, experiments and checks, so that others with more compute can test whether the step from the right file to the right fix can be trained or engineered away.

## Data and code availability

Dataset (runs, tasks, training sets, experiments, checks and tools): https://huggingface.co/datasets/francisjoseph-ml/swe-groundwork. Code, this paper and the scripts that recompute its numbers and figures (`paper/paper_numbers.py`, `paper/make_figures.py`): https://github.com/francisjoseph-ml/swe-groundwork. Our scripts, labels and texts are released under the Apache License 2.0; task contents keep the licences of their repositories (listed per repository), and the competition's harness texts are not included.

## Acknowledgements

We thank the organisers of the Gemma 4 Developer Agent competition for the harness and the scorer, and Kaggle for its free GPU quota; W. E. Henao for the public notebook that served as our baseline; Mobassir for the public task set and the analysis of leaderboard resolution; and Nebius for the SWE-rebench tasks.

## References

[1] C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, K. Narasimhan. SWE-bench: Can Language Models Resolve Real-World GitHub Issues? ICLR 2024. arXiv:2310.06770.

[2] J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. Narasimhan, O. Press. SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering. NeurIPS 2024. arXiv:2405.15793.

[3] X. Wang et al. OpenHands: An Open Platform for AI Software Developers as Generalist Agents. ICLR 2025. arXiv:2407.16741.

[4] C. S. Xia, Y. Deng, S. Dunn, L. Zhang. Agentless: Demystifying LLM-based Software Engineering Agents. arXiv:2407.01489, 2024.

[5] J. Pan, X. Wang, G. Neubig, N. Jaitly, H. Ji, A. Suhr, Y. Zhang. Training Software Engineering Agents and Verifiers with SWE-Gym. ICML 2025. arXiv:2412.21139.

[6] J. Yang, K. Lieret, C. E. Jimenez, A. Wettig, K. Khandpur, Y. Zhang, B. Hui, O. Press, L. Schmidt, D. Yang. SWE-smith: Scaling Data for Software Engineering Agents. arXiv:2504.21798, 2025.

[7] I. Badertdinov et al. SWE-rebench: An Automated Pipeline for Task Collection and Decontaminated Evaluation of Software Engineering Agents. NeurIPS 2025. arXiv:2505.20411.

[8] Y. Wei et al. SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software Evolution. NeurIPS 2025. arXiv:2502.18449.

[9] Nebius. SWE-agent-trajectories. Hugging Face dataset nebius/SWE-agent-trajectories, CC BY 4.0.

[10] I. Bouzenia, M. Pradel. Understanding Software Engineering Agents: A Study of Thought-Action-Result Trajectories. ASE 2025. arXiv:2506.18824.

[11] O. Majgaonkar, Z. Fei, X. Li, F. Sarro, H. Ye. Understanding Code Agent Behaviour: An Empirical Study of Success and Failure Trajectories. arXiv:2511.00197, 2025.

[12] S. Liu, F. Liu, L. Li, X. Tan, Y. Zhu, X. Lian, L. Zhang. An Empirical Study on Failures in Automated Issue Solving. arXiv:2509.13941, 2025.

[13] M. Kim, D. Wang, S. Cui, F. Farmahinifarahani, T. Y. Zhuo, S. Garg, B. Ray, R. Mukherjee, V. Kumar. Coherence Collapse: Diagnosing Why Code Agents Fail After Reaching the Right Code. arXiv:2603.24631, 2026.

[14] E. Al-Haque, B. Johnson. What Makes Software Issue Resolution Tasks Difficult for Agents? ESEM 2026. arXiv:2608.18280.

[15] M. Cemri et al. Why Do Multi-Agent LLM Systems Fail? arXiv:2503.13657, 2025.

[16] Y. Wang, M. Pradel, Z. Liu. Are "Solved Issues" in SWE-bench Really Solved Correctly? An Empirical Study. ICSE 2026. arXiv:2503.15223.

[17] R. Aleithan, H. Xue, M. M. Mohajer, E. Nnorom, G. Uddin, S. Wang. SWE-Bench+: Enhanced Coding Benchmark for LLMs. arXiv:2410.06992, 2024.

[18] S. Liang, S. Garg, R. Zilouchian Moghaddam. The SWE-Bench Illusion: When State-of-the-Art LLMs Remember Instead of Reason. arXiv:2506.12286, 2025.

[19] E. Miller. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. arXiv:2411.00640, 2024.

[20] L. Madaan, A. K. Singh, R. Schaeffer, A. Poulton, S. Koyejo, P. Stenetorp, S. Narang, D. Hupkes. Quantifying Variance in Evaluation Benchmarks. arXiv:2406.10229, 2024.

[21] A. Blum, M. Hardt. The Ladder: A Reliable Leaderboard for Machine Learning Competitions. ICML 2015. arXiv:1502.04585.

[22] R. Roelofs, V. Shankar, B. Recht, S. Fridovich-Keil, M. Hardt, J. Miller, L. Schmidt. A Meta-Analysis of Overfitting in Machine Learning. NeurIPS 2019.

[23] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. arXiv:2106.09685.

[24] T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023. arXiv:2305.14314.

[25] R. Rafailov, A. Sharma, E. Mitchell, S. Ermon, C. D. Manning, C. Finn. Direct Preference Optimization: Your Language Model Is Secretly a Reward Model. NeurIPS 2023. arXiv:2305.18290.

[26] K. Ethayarajh, W. Xu, N. Muennighoff, D. Jurafsky, D. Kiela. KTO: Model Alignment as Prospect Theoretic Optimization. ICML 2024. arXiv:2402.01306.

[27] E. Zelikman, Y. Wu, J. Mu, N. D. Goodman. STaR: Bootstrapping Reasoning With Reasoning. NeurIPS 2022. arXiv:2203.14465.

[28] N. F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni, P. Liang. Lost in the Middle: How Language Models Use Long Contexts. TACL 2024. arXiv:2307.03172.

[29] Google DeepMind. Gemma 4 model card. 2026. https://ai.google.dev/gemma/docs/core/model_card_4

[30] Kaggle. Google - The Gemma 4 Developer Agent Competition. 2026. https://www.kaggle.com/competitions/gemma-4-developer-agent

[31] W. E. Henao. Gemma 4 Agent: Budget-Fit Single Agent. Kaggle notebook, Apache License 2.0, 2026.

[32] Mobassir. Why Your Leaderboard Can't See a 3-Point Gain. Kaggle notebook, 2026; dataset mobassir/swe-agent-eval-validity-gemma4.

[33] F. Joseph. What Moves a 4-Bit Coding Agent, and What Silently Breaks It. Kaggle writeup, Gemma 4 Developer Agent Paper Track, November 2026. Errata: ERRATA.md in the dataset.

## Appendix A: every experiment

All 64 experiments of the release, generated from `experiments/experiments.jsonl`. Place: board, kaggle (the organisers' harness in a Kaggle notebook), bench (the organisers' code with the model served through an API), lab, old lab (our first local harness, later found faulty in five ways), train (a check on the trained weights), offline (counted on recorded runs). The bar was written before the run; a dash means the row is a measurement or a finding. Board results in this table are public scores; private scores are in Table 3.

<!-- APPENDIX_A -->

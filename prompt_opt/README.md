# Prompt optimization

PromptAgent-style search over the instruction for a frozen `Qwen/Qwen3-VL-8B-Instruct` target, with `Qwen/Qwen3-VL-32B-Instruct` or the 8B model itself as the optimizer. Only the instruction text changes; the input framing (Image A, Image B, instruction) and the scoring are the shared ones in `ppsafety/`.

| Path | Purpose |
|---|---|
| `promptagent_safety/run_promptagent.py` | Search (MCTS over error-guided instruction revisions) and validation selection. |
| `promptagent_safety/pa_core.py` | Search tree, reward and prompt-format checks. |
| `promptagent_safety/test_*.py` | CPU tests of the search logic. |
| `score_prompts.py` | Scores a folder of candidate instructions on a split with the shared scorer. |

The recorded runs are launched through `python -m repro.run`, which selects the runner version used for each seed (`repro/RUN_HISTORY.md`). Commands, settings and the verification procedure are in the root `README.md` (section 5) and `docs/PROMPT_OPT_SUBMISSION_README.md`. The six selected instructions are in `prompts/selected/`.

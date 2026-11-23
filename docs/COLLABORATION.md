# Working together

Two tracks share one data pipeline and one scoring method. The comparison is only fair if both tracks use exactly the same frozen pieces.

## Who owns what

| Folder | Owner (GitHub) | Contents |
|---|---|---|
| `ppsafety/` | shared: @Sealxuyh and @hbinfromk | data prep, splits, baseline prompt, scoring, comparison |
| `prompts/` | shared: @Sealxuyh and @hbinfromk | `baseline.txt` (frozen), `optimized.txt` (added by the prompt track at the end) |
| `docs/` | shared: @Sealxuyh and @hbinfromk | workflow, this file |
| `tests/` | shared: @Sealxuyh and @hbinfromk | checks on the frozen pieces |
| `finetune/` | Yuhan, @Sealxuyh | LoRA/QLoRA training: local smoke test, Colab/Kaggle notebook, cluster jobs |
| `prompt_opt/` | Hyebin, @hbinfromk | prompt optimization: candidates, `score_prompts.py`, round log |
| `results/` | both | run outputs (gitignored), see `results/README.md` |

Shared folders change only through a pull request that both of us approve. `.github/CODEOWNERS` requests the right reviewers automatically.

## What is frozen

These are fixed since the splits were made. Changing any of them changes every result, so it needs agreement from both of us and a re-run of every configuration.

- **The test split**: `test.jsonl` (5,603 pairs from Atlanta, Houston, Montreal and Philadelphia). Rebuilt with `python -m ppsafety.prepare` using the arguments in `docs/WORKFLOW.md`; check the pair_id list against the recorded hash.
- **The baseline prompt**: `BASELINE_PROMPT` in `ppsafety/prompts.py` = `prompts/baseline.txt` (`tests/test_prompts.py` checks they match).
- **The scoring method** in `ppsafety/scoring.py`: the message framing (`Image A: <image>`, `Image B: <image>`, then the instruction), P(A) vs P(B) from the next-token logits, both image orders, prediction = A if P(A) ≥ 0.5.
- **The metrics and the comparison** in `ppsafety/compare.py`: accuracy (primary), swap consistency, A-rate; paired difference with 95% CI, McNemar, and the preregistered paired t-test.

## Contract for prompt optimization

- A candidate prompt is plain text that replaces only the instruction part. Scoring always shows Image A then Image B.
- It must ask for a single letter, A or B, because scoring reads the A vs B next-token probability.
- Optimize with train and val only. Test is scored once per final configuration.
- The final prompt is saved as `prompts/optimized.txt` and scored on test with the same `python -m ppsafety.scoring` command as everything else.
- The combined condition is the fine-tuned adapter plus `prompts/optimized.txt`.

## Fine-tuning follows the same rules

- Training and model selection use train and val only.
- The fine-tuned model is scored with the baseline prompt and the same scoring command (`--adapter`).

## Git workflow

1. Never commit to `main` directly. Make a branch per piece of work: `pe/<topic>` for prompt optimization, `ft/<topic>` for fine-tuning, `shared/<topic>` for anything in `ppsafety/`, `prompts/` or `tests/`.
2. Open a pull request into `main`. Changes to shared folders (`ppsafety/`, `prompts/`, `docs/`, `tests/`) need approval from both of us; changes inside your own track folder can be merged by you.
3. Never commit data, images, model weights, adapters or run outputs. `.gitignore` covers `data/`, `saves/`, `results/*`, `*.zip`, `*.safetensors`. Check `git status` before committing.
4. Before a pull request that touches shared code, run `python tests/test_prompts.py`.

## Run naming

Every scored run writes `results/<track>/<run name>/metrics.json` and `predictions.csv`. Tracks: `baseline`, `finetune`, `prompt_opt`, `combined`. Run names end in `_val` or `_test`. Any two runs on the same pairs can be compared with `python -m ppsafety.compare A/predictions.csv B/predictions.csv`.

## Sharing data

Data is not in the repo. Each of us needs the Place Pulse images plus the split files:

- Images and votes: `place-pulse-2.0.zip` (2.6 GB), extracted outside any synced folder.
- Splits: `train.jsonl`, `val.jsonl`, `test.jsonl` from `python -m ppsafety.prepare` (rebuild them with the same arguments and seed; the pair_ids come out identical, only the image paths differ). Image paths inside are absolute, so pass `--images <your image folder>` to scoring.

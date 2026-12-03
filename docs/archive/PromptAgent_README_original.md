# Place Pulse: PromptAgent-style multimodal optimization

This replaces the **method**, not the results, of `run_prompt_round1.py`.
That earlier file was fixed-candidate screening, not PromptAgent.

This implementation follows the supplied CSE paper, Experimental Setting p.5,
and the PromptAgent paper, section 3.2 / Algorithm 1 / Appendix A.3. It is an
independent multimodal adaptation, not a copy of the official implementation.
Official project: https://github.com/maitrix-org/PromptAgent
Qwen model: https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct

## What is already finished

The reported Qwen3-VL-8B fixed-prompt **validation** run has n=644,
accuracy=0.6583850932, swap_consistency=0.8726708075, pred_A_rate=0.5636645963.
Its results remain valid. Baseline test, the proposal's 50-pair free-generation
format audit, the 32B reference, and CLIP reference are not confirmed complete.
No test evaluation is needed to start prompt search.

## Method contract

| Item | Implementation |
|---|---|
| Target | Existing frozen Qwen3-VL-8B and unchanged `ppsafety.scoring` |
| Initial state | `BASELINE_PROMPT`, not a hand-written new candidate |
| Optimizer | Local Qwen3-VL-32B-Instruct, fixed weights, no API |
| Reward pool | 150 original training pairs, split seed 42 |
| Error pool | Remaining original training pairs; `_swap` rows removed |
| Optimizer evidence | 5 current-prompt mistakes per batch, 10 actual images, reference A/B, predicted A/B, P(A), prediction probability |
| Action | Separate error-reflection generation then prompt-rewrite generation |
| Search | UCT selection, width-3 expansion, greedy rollout, cumulative-return backup |
| Defaults | 10 MCTS iterations, 3 revisions per expansion, depth 5, exploration weight 2.5 |
| Reward | Original-order accuracy on the SAME 150 train pairs for every prompt |
| Swapped scoring | Existing scorer evaluates both orders; swap consistency is diagnostic, not added to search reward |
| Selection | Separate command scores all unique generated prompts + baseline on full val=644 |
| Tie break | Val accuracy, then swap consistency, then baseline, then smaller node ID |
| Test | Neither command opens test.jsonl |
| Seeds | Run search with 1, 2, 3; keep reward split seed=42 for every run and optimizer control |

The optimizer receives no validation images, errors, rewards, or test information.
At a node, target predictions are refreshed under that node's prompt before errors
are sampled. Three disjoint error batches are preferred; if scanning the complete
pool finds only 5–14 mistakes, independently sampled batches can overlap. With
fewer than five mistakes, that node becomes terminal and the event is logged.

Q(child) is the mean **sum** of rewards from that child through each simulated
terminal node. It is not the immediate accuracy and not just the final reward.
Unvisited children receive infinite UCT priority; ties use a seeded RNG.

## Explicit implementation choices

- CSE's 10 iterations/depth 5 override the original paper's different experiment
  budgets. An iteration includes multiple depths; **10 iterations is not 30
  candidate evaluations or 30 optimizer calls**. With width 3 and depth 5, there
  are at most 150 generated nodes plus the root, and at most 300 optimizer calls
  (reflection + rewrite). Exact totals depend on previously expanded branches.
- The paper's optional early-stopping heuristic is disabled; depth is the primary
  stopping criterion. Record this choice as a PromptAgent-style adaptation.
- CSE requires final validation selection. All unique generated prompts are
  evaluated after the tree is frozen, instead of the original paper's best-path
  output heuristic. No validation result enters tree search.
- Optimizer decoding is greedy, max_new_tokens=1024. Seeds affect error sampling
  and MCTS tie breaking. Fixed seeds do not guarantee bitwise reproducibility
  across hardware/software versions; versions, devices and generated responses
  are logged. Invalid/truncated rewrite outputs stop the run and are retained;
  there are no uncounted repair calls or silent manual replacements.
- Identical prompt text can occur at multiple tree nodes. Its reward is cached;
  validation evaluates the unique text only once.
- The separate 150-pair reward pool is disjoint by **pair ID**, as specified in
  the proposal; this does not claim image-disjointness within train.
- There is no automatic resume in this initial implementation. Partial tree,
  per-call logs and predictions are saved for diagnosis. Never treat a run
  without `search_complete.json` as finished. Re-run with a new output directory.

## Installation

Unzip this folder into the existing repository's `prompt_opt/` directory:

    qwen3vl-placepulse-safety/prompt_opt/promptagent_safety/

Use the working `(ppsafety)` environment. No package upgrade is required by the
script. It imports the existing scorer; it does not change shared source files,
the baseline prompt, splits, model weights, or `prompts/optimized.txt`.

CPU logic checks:

```bash
python -m unittest discover -s prompt_opt/promptagent_safety -p 'test_*.py' -v
python prompt_opt/promptagent_safety/run_promptagent.py search --help
```

## Before GPU execution

Confirm the real optimizer model directory, free disk, and available GPUs:

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
df -h /media/remap
find /media/remap/hkim3362/ICE -type f -name config.json -path '*Qwen3-VL-32B-Instruct*' 2>/dev/null
```

The code never downloads a model. Supply the actual local directory containing
the 32B `config.json`, processor and weights. Absence of a search result means the
searched directory does not contain a matching config, not proof it is nowhere
else. Do not download weights to the nearly-full home filesystem.

The example below assumes four available 48GB GPUs. Logical GPU 0 holds the
8B target; logical GPUs 1,2,3 hold the bf16 32B optimizer with a 40GiB weight
allocation cap per GPU, leaving activation headroom. This layout has NOT been
tested on your server. Check free memory and adapt the device list first.
The previous `CUDA_VISIBLE_DEVICES=0` hides the other GPUs; it must be changed
for the multi-GPU example. GPU indices in arguments are logical indices after
CUDA_VISIBLE_DEVICES filtering. CPU/disk offload is rejected.

## Smoke test, then main search

From the repository root, after confirming model path and GPU availability:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OPT_MODEL='/replace/with/actual/Qwen3-VL-32B-Instruct'
mkdir -p logs

# Pipeline smoke test only. Do NOT use this as the paper's main result.
python -u prompt_opt/promptagent_safety/run_promptagent.py search \
  --optimizer-model "$OPT_MODEL" --iterations 1 --depth 1 \
  --out results/prompt_opt/pa32_smoke

# Proposal budget, first seed.
nohup python -u prompt_opt/promptagent_safety/run_promptagent.py search \
  --optimizer-model "$OPT_MODEL" --seed 1 \
  --out results/prompt_opt/pa32_s1 > logs/pa32_s1.log 2>&1 &
```

Defaults for target model, data and images are the paths already used on
analytica. Main search prints `SEARCH COMPLETE` on success. Inspect logs first.
Run seeds 2 and 3 sequentially with distinct outputs, keeping the same reward
pool, model settings and search budget. Do not launch overlapping jobs onto the
same occupied GPUs.

## Final validation selection (separate process; no optimizer loaded)

```bash
python -u prompt_opt/promptagent_safety/run_promptagent.py select-val \
  --search-dir results/prompt_opt/pa32_s1 \
  --out results/prompt_opt/pa32_s1_val
```

This re-evaluates baseline as a control under the same target placement and
scores all unique candidates. It can be more expensive than train reward
evaluation; the number of candidates is printed. Check root baseline against
the completed 65.84% run before drawing conclusions.

Outputs:

- `leaderboard.csv`: validation ranking.
- `selection.json`: selected node, accuracy, swap consistency, A rate and gain
  relative to the baseline in this same run.
- `optimized.txt`: selected prompt for THIS seed; may be baseline if it wins.
- `node_NNNN/predictions.csv`: same format as the shared scorer.

Freeze selected prompts per seed before final test evaluation. The project's
shared `prompts/optimized.txt` can later receive the agreed final prompt; this
script deliberately preserves it. Do not use validation errors as optimizer
feedback, and do not keep modifying settings based on test performance.

## 8B self-optimizer control

Use the same target path as `--optimizer-model`. The script reuses the SAME
frozen 8B model, alternating scoring and generation. The evidence, reward pool,
budget, decoding and validation procedure remain the same:

```bash
export CUDA_VISIBLE_DEVICES=0
python -u prompt_opt/promptagent_safety/run_promptagent.py search \
  --optimizer-model /media/remap/hkim3362/ICE/models/Qwen3-VL-8B-Instruct \
  --optimizer-gpus 0 --seed 1 --out results/prompt_opt/pa8_s1
```

Run with seeds 1,2,3 as for the main condition. This is a control, not a
substitute for the specified 32B-optimizer condition. The optional single-round
ablation is not automatically reported by this package.

## Logs and accounting

`manifest.json` records pool IDs, hashes, software versions and configuration.
`tree.json` records prompts, parents, error IDs, reflections, rewards, visits,
Q-values and paths. `optimizer_calls/` records both calls per revision, actual
token counts, full responses and five error examples (paths + labels/probabilities).
`reward/` preserves predictions on the 150-pair reward pool.

`costs.json` separates target reward/error/validation time and optimizer time.
Active GPU hours = synchronized call wall time × GPU count. These are allocated
device time estimates, not hardware-utilization measurements. Reserved GPU hours
are reported separately for the search wall time, including idle model devices.
Model-load times are separate. Input token counts include expanded image tokens.

## Validation scope

CPU tests cover MCTS cumulative-return backup, unvisited UCT, branching/depth,
seed reproducibility, train/reward exclusion and output-format validation.
They do not validate model quality, actual GPU memory fit, multi-image processor
compatibility, or generated-prompt format in a real 32B run. The GPU smoke test
is required before the full search. Neither experiment has been run here.

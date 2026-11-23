# results/

Run outputs. Everything here except this file is gitignored (predictions contain image paths and can be large). Share final tables through the paper or a pull request that adds a small summary, not raw outputs.

Layout: `results/<track>/<run name>/`, each with

- `metrics.json`: n, accuracy, swap_consistency, pred_A_rate, and what was scored (data, model, adapter, prompt)
- `predictions.csv`: one row per pair: `pair_id, image_a, image_b, label, p_A, p_A_swapped, pred, pred_swapped, correct, consistent`

| Track | Who writes it | Example run names |
|---|---|---|
| `baseline/` | either | `val`, `test` (fixed prompt, no adapter) |
| `finetune/` | Yuhan | `qwen3vl-8b-pp2-lora_val`, `lr1e-4_val`, `ft_s1_test` |
| `prompt_opt/` | Hyebin | `round1_val/` (from `score_prompts`, one subfolder per prompt plus `leaderboard.csv`), `optimized_test` |
| `combined/` | either | `combo_s1_test` (adapter + `prompts/optimized.txt`) |

Run names end in `_val` or `_test` so the split is obvious. Test runs are made once per final configuration.

Compare any two runs scored on the same pairs:
```bash
python -m ppsafety.compare results/baseline/test/predictions.csv results/finetune/ft_s1_test/predictions.csv
```

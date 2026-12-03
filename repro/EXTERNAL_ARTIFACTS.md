# External artifacts and remaining submission gaps

## Included
- Full code for shared preparation/scoring, PromptAgent-style search, supplied fine-tuning track.
- Prompt-track final per-pair predictions and source-matched search histories.
- Fine-tuning summary metrics and comparisons as supplied by the teammate.

## External downloads
- Place Pulse 2.0: https://centerforcollectivelearning.org/urbanperception (Resources → Data).
- Target: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
- Optimizer: https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct
- Fine-tuning toolkit: original cluster setup uses https://github.com/hiyouga/LLaMA-Factory; exact training commit not recorded in uploaded files.

## Team must supply for checkpoint-based fine-tuning reproduction
- `final_s1`, `final_s2`, `final_s3` adapters: links NOT PROVIDED in source archive.
- Fine-tuning baseline and three seed `predictions.csv` files: NOT PROVIDED.
- Exact LLaMA-Factory commit/environment and training logs: NOT PROVIDED.

Do not invent public checkpoint URLs. Before submitting, replace the missing-link statements with actual accessible downloads or explain the retraining-only route. Verify access while signed out or using the instructor's intended access method.

Planned 32B zero-shot, CLIP, per-city analysis, free-generation format audit and Bradley–Terry analyses are not marked completed by this submission merely because they appear in proposal documents.

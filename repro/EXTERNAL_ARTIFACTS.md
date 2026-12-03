# External artifacts

## In this repository
- Shared preparation/scoring code (`ppsafety/`), PromptAgent-style search (`prompt_opt/promptagent_safety/`), fine-tuning code and configuration (`finetune/`).
- Prompt track: per-pair test predictions, metrics and comparisons (`results/final_test/`), the six frozen selected prompts (`results/prompt_opt/frozen_test_prompts/`, also `prompts/selected/`), and each search's manifest and cost records (`results/prompt_opt/<run>/`).
- Fine-tuning track: per-pair predictions and metrics of the H100 baseline, the three fine-tuned seeds, the validation ablations, the CLIP reference and the ranking analysis (`results/h100/`).

## External downloads
- Place Pulse 2.0 (raw TSV export): https://www.dropbox.com/scl/fi/j19aw939mvgz2prdfo722/place-pulse-2.0.zip?e=1 (original source: https://centerforcollectivelearning.org/urbanperception, Resources -> Data).
- Target model: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
- Optimizer model: https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct
- Fine-tuned LoRA adapters (seeds 1, 2, 3; one subfolder per seed): https://huggingface.co/Eigenyuhan/qwen3vl-8b-placepulse-safety-lora
- Fine-tuning toolkit: https://github.com/hiyouga/LLaMA-Factory (version 0.9.6.dev0).

## Not included
- Street-view images and model weights (download from the links above).
- Full prompt-search histories (per-call optimizer inputs/outputs and reward caches, about 3,000 files). Their file paths exceed the Windows path limit, so they are kept in the prompt-track submission archive rather than in git. The manifests and cost records of every search are included.
- The exact LLaMA-Factory commit was not recorded; the package version is.

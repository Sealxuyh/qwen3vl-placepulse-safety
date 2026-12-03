# PromptAgent-style safety search

For the submission setup, portable commands, and completed results, read the repository's **[root README](../../README.md)** and **[run history](../../repro/RUN_HISTORY.md)**.

This directory contains the final runner: malformed prompts are repaired up to three times, then rejected if still invalid. A rejected child is skipped; no valid children terminates the node. Raw calls and rejection logs are retained. Search weights remain frozen. There is no automatic resume; use a new output directory after a failed execution.

Historical runs used different format policies. `python -m repro.run` chooses the matching source snapshot automatically. Direct execution of this directory's runner uses the final policy and retains original server-specific defaults; always supply explicit `--data`, `--images`, `--target-model`, `--optimizer-model`, `--optimizer-gpus`, and `--out` when launching directly.

CPU tests:

```bash
python -m unittest discover -s prompt_opt/promptagent_safety -p 'test_*.py' -v
```

The original detailed README is retained as `docs/archive/PromptAgent_README_original.md`; its initial four-GPU example and no-repair description are historical, not the recommended final workflow.

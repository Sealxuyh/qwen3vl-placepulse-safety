# Recorded search policies and source provenance

| Optimizer | Seed | Completed search directory | Runner policy |
|---|---:|---|---|
| 32B | 1 | pa32_s1_casefix | casefix |
| 32B | 2 | pa32_s2 | casefix |
| 32B | 3 | pa32_s3 | casefix |
| 8B | 1 | pa8_s1 | casefix |
| 8B | 2 | pa8_s2_retry | retry |
| 8B | 3 | pa8_s3_skipinvalid | skipinvalid |

- `casefix`: case-insensitive final fixed-sentence match, 20–250 words, exactly one PROMPT block; invalid output stops search.
- `retry`: initial attempt plus up to three format repairs; still-invalid output stops search. Seed 2 used four repair calls across the search.
- `skipinvalid`: same repair cap; a still-invalid child is rejected and skipped. Seed 3 used five extra rewrite calls and rejected one candidate. Its altered trajectory had 96 nodes, rather than 100. This does not mean four candidates were rejected.

Repair decisions were triggered by format failures before final test scoring. Nevertheless, realized call budgets differ; do not describe these as perfectly matched generation budgets. Later policies are not retroactively applied to earlier reported experiments.

`repro.run` validates each selected source file's hash against the archived search manifest. `ppsafety/` and `pa_core.py` are not changed. The historical scripts import `pa_core` through a PYTHONPATH set by the wrapper. GPU and data paths are explicit command arguments; machine-specific absolute paths in the recorded manifests, logs and predictions are replaced by the placeholders `<WORK>/` and `<HOME>/`.

A separate issue with CUDA peer transfers on the original machine produced invalid model outputs in diagnostics. Completed 32B runs used physical GPUs 0,2,3 (target logical 0; optimizer logical 1,2). Those diagnostic failures are not experimental results.

Final selected prompt paths: `results/prompt_opt/frozen_test_prompts/{baseline,pa32_s1,pa32_s2,pa32_s3,pa8_s1,pa8_s2,pa8_s3}.txt`. No single test-best prompt is silently copied to `prompts/optimized.txt`. Any combined condition must explicitly identify its validation-selected prompt.

Cost reporting: completed search and validation costs are available in each run's `costs.json`. Do not label these as total project compute: failed attempts, model load time, test inference, and fine-tuning are separate or incompletely timed. Full validation predictions for nonselected/nonbaseline candidates were omitted in the compact archive; their metrics, rankings, selected prompt, and raw search evidence are retained.

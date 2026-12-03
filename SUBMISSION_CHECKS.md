# Packaging checks (2026-12-02)

Passed in the packaging CPU environment:
- Frozen baseline prompt matches the shared constant.
- 7 original PromptAgent logic/orchestration tests.
- 6 new submission tests: duplicate IDs, invalid correctness, wrong split, historical hashes, frozen-source hashes, portable self-optimizer command and output-overwrite prevention.
- All Python files compile; supplied shell scripts pass `bash -n`.
- Result verifier: six distinct prediction files each have exactly 5,603 unique frozen IDs, matching labels, valid correctness/consistency flags, and metrics matching per-pair records.
- Frozen selected-prompt hashes and unchanged shared-source hashes match.
- Historical runner snapshots match the run manifests for all six searches.
- Exact McNemar and Student-t checks reproduced; group means/SD match the report.
- GPU search command dry run checked; no GPU model was loaded during packaging.
- ZIP integrity and clean-extraction result verification checked before delivery.

Limits: no training or GPU inference was rerun; model-download accessibility and full GPU dependency installation were not tested. No claim is made that the package includes fine-tuning adapters or their missing per-pair predictions. Statistical/bootstrap independence caveats are stated in the README.

Packaging changes: added root README, repro launch/verification/tests, source hashes and provenance docs; replaced stale PromptAgent README with current guidance (original retained under docs/archive); cleared notebook outputs only. Shared scoring/preparation/comparison code, baseline prompt, search algorithms, and fine-tuning Python/shell/config files were preserved. Git metadata, bytecode, egg-info, nested ZIPs, and redundant validation predictions were excluded.

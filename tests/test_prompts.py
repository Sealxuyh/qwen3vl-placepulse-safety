"""The preregistered prompt exists in two places; they must stay identical.

  python -m pytest tests        or        python tests/test_prompts.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ppsafety.prompts import BASELINE_PROMPT, PROMPTS_DIR, load_prompt  # noqa: E402


def test_baseline_file_matches_constant():
    assert load_prompt(os.path.join(PROMPTS_DIR, "baseline.txt")) == BASELINE_PROMPT


def test_baseline_candidate_matches_constant():
    path = os.path.join(os.path.dirname(PROMPTS_DIR), "prompt_opt", "candidates", "00_baseline.txt")
    assert load_prompt(path) == BASELINE_PROMPT


def test_baseline_asks_for_single_letter():
    assert "Return only 'A'" in BASELINE_PROMPT and "'B'" in BASELINE_PROMPT


if __name__ == "__main__":
    test_baseline_file_matches_constant()
    test_baseline_candidate_matches_constant()
    test_baseline_asks_for_single_letter()
    print("ok: prompts/baseline.txt matches BASELINE_PROMPT")

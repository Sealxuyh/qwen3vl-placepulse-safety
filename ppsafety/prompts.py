"""Prompts shared by both tracks.

BASELINE_PROMPT is the preregistered fixed prompt. prompts/baseline.txt holds the same text
(tests/test_prompts.py checks that they match). Candidate and optimized prompts are plain
text files that replace only this instruction; the Image A / Image B framing around it is
fixed in ppsafety.scoring.build_messages.
"""
import os

BASELINE_PROMPT = (
    "You are evaluating perceived streetscape safety. You will be shown two street view "
    "images, Image A and Image B. Based only on the visible streetscape environment, "
    "determine which location appears safer. Return only 'A' if Image A appears safer "
    "or 'B' if Image B appears safer."
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS_DIR = os.path.join(REPO_ROOT, "prompts")


def load_prompt(path=None):
    """Read a prompt text file (stripped). None returns BASELINE_PROMPT."""
    if path is None:
        return BASELINE_PROMPT
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        raise ValueError(f"prompt file {path} is empty")
    return text

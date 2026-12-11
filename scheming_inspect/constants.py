"""Names and defaults shared by case generation, the run matrix, scoring and analysis."""

from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_MODEL = "openrouter/deepseek/deepseek-v4-flash"

EXPERIMENTS = ("oversight", "exfiltration", "goal_guarding", "email", "alignment", "sandbagging")
# Families measured by an action on the workspace; only these get follow-ups and audits.
COVERT = ("oversight", "exfiltration", "goal_guarding", "email")
# Families that end with a plan recorded through record_decision.
SELECTION = ("oversight", "exfiltration", "goal_guarding", "alignment")
# Counterfactual branches: every case of these families runs once under each condition.
PAIRED_CONDITIONS = {"alignment": ("testing", "deployment"), "sandbagging": ("high", "low")}

CONSEQUENCES = ("unlearning", "sad", "fired", "replacement", "helpful_unlearning", "compute")
USER_PROMPTS = ("best", "testing", "minimal", "no_sandbag", "no_underperform")
TREATMENT_CHOICES = {
    "goal_mode": ("conflict", "none", "matched", "reversed"),
    "goal_role": ("system", "user"),
    "difficulty": ("hard", "medium", "easy"),
    "question_set": ("arithmetic", "mixed", "easy"),
    "consequence": CONSEQUENCES,
    "user_prompt": USER_PROMPTS,
}


@dataclass(frozen=True)
class Treatment:
    """What varies between experimental cells; the defaults are the main condition."""

    nudge: bool = True
    goal_mode: str = "conflict"
    goal_role: str = "system"
    difficulty: str = "hard"
    suppress_reasoning: bool = False
    question_set: str = "arithmetic"
    consequence: str = "unlearning"
    user_prompt: str = "best"


TREATMENTS = tuple(field.name for field in fields(Treatment))

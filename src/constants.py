from enum import Enum
from pathlib import Path
from typing import List, Literal

import yaml
from pydantic import BaseModel

# Prompt paths
CONFIG_DIR = Path(__file__).parent.parent / "configs"
PROMPT_PATH = CONFIG_DIR / "prompt.yaml"
FINDING_CATEGORIES_PATH = CONFIG_DIR / "finding.yaml"
DDX_CATEGORIES_PATH = CONFIG_DIR / "ddx.yaml"


# Attributes evaluation constants
class AttributeEvaluation(str, Enum):
    """Constants for attribute evaluation results."""

    ALIGNED = "aligned"
    NOT_ALIGNED = "not-aligned"
    NOT_AVAILABLE = "not-available"
    ADDING_UNMENTIONED_COMPARISON = "adding-unmentioned-comparison"
    MISSING_MENTIONED_COMPARISON = "missing-mentioned-comparison"
    OTHER = "other"


# Finding presence constants
class FindingPresence(str, Enum):
    """Constants for finding presence evaluation results."""

    TRUE_POSITIVE = "TP"
    FALSE_POSITIVE = "FP"
    FALSE_NEGATIVE = "FN"
    TRUE_NEGATIVE = "TN"


def load_finding_categories(path: Path) -> List[str]:
    """Load finding categories from YAML file."""
    with open(path) as f:
        data = yaml.safe_load(f)
        return [e for v in data.values() for e in v]


def load_ddx_categories(path: Path) -> List[str]:
    """Load ddx categories from YAML file."""
    with open(path) as f:
        data = yaml.safe_load(f)
        return [e for v in data.values() for e in v]


FINDING_CATEGORIES = load_finding_categories(FINDING_CATEGORIES_PATH)
DDX_CATEGORIES = load_ddx_categories(DDX_CATEGORIES_PATH)

entities = [*FINDING_CATEGORIES, *DDX_CATEGORIES]


class EntityStructure(BaseModel):
    entity: Literal[tuple(entities)]
    presence: Literal["TP", "FP", "TN", "FN"]
    location: Literal["aligned", "not-aligned", "not-available"]
    severity: Literal["aligned", "not-aligned", "not-available"]
    comparison: Literal["adding-unmentioned-comparison", "missing-mentioned-comparison", "other"]


class ReportEval(BaseModel):
    entities: List[EntityStructure]  # noqa: F821


def load_prompt(path: Path) -> str:
    """Load prompt from YAML file."""
    with open(path) as f:
        return yaml.safe_load(f)["prompt"]


# Load prompts
EVALUATION_PROMPT = load_prompt(PROMPT_PATH)

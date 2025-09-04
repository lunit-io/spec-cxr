# How to compute entity-level scores

This script computes macro F1 scores for each entity across multiple ground truth (GT) and prediction report pairs using the SPEC-CXR metric.

## Overview

The script evaluates chest X-ray reports by:

1. Using SPECCXRMetric to extract and evaluate entities from each GT-pred report pair
2. Computing precision, recall, and F1 scores for each entity across all pairs
3. Calculating macro averages for entities with different minimum positive case thresholds
4. Following the output format from `evaluation_output.py`

## Input Format

The script expects JSON files with the following structure:

### Ground Truth File (`--gt`)

```json
[
  {
    "case_id": "case_001",
    "report": "Stable small right pneumothorax. Right-sided rib fracture is noted."
  },
  {
    "case_id": "case_002",
    "report": "Mild cardiomegaly. Small left pleural effusion. No acute findings."
  }
]
```

### Predictions File (`--pred`)

```json
[
  {
    "case_id": "case_001",
    "report": "Small left pneumothorax. Mild cardiomegaly. No pleural effusions."
  },
  {
    "case_id": "case_002",
    "report": "Mild cardiomegaly. Small right pleural effusion. No acute findings."
  }
]
```

## Usage

### Command Line

```bash
python spec_cxr_evaluation.py --gt ground_truth.json --pred predictions.json --output results.json
```

### Arguments

- `--gt`: Path to ground truth JSON file (required)
- `--pred`: Path to predictions JSON file (required)
- `--output`: Path to save detailed results as JSON (optional)
- `--model`: Model to use for evaluation (default: gpt-4o)

### Python API

```python
from spec_cxr_evaluation import evaluate_spec_cxr_pairs, print_results
from src.spec_cxr import SPECCXRMetric

# Load your data
gt_data = [...]  # List of dicts with 'case_id' and 'report'
pred_data = [...]  # List of dicts with 'case_id' and 'report'

# Initialize evaluator
evaluator = SPECCXRMetric(model_name="gpt-4o")

# Run evaluation
results = evaluate_spec_cxr_pairs(gt_data, pred_data, evaluator)

# Print results
print_results(results)
```

## Output Format

The script produces both console output and detailed JSON results.

### Console Output

```
SPEC-CXR Evaluation Results:
================================================================================
Entity                                    | Precision  | Recall     | F1         | TP/FP/FN/TN
--------------------------------------------------------------------------------
Pneumothorax                              | 0.7500     | 0.6000     | 0.6667     | 3/1/2/4
Pleural Effusion                          | 0.8000     | 0.8000     | 0.8000     | 4/1/1/4
Cardiomegaly                              | 1.0000     | 1.0000     | 1.0000     | 3/0/0/7
Rib Fracture                              | 0.5000     | 0.5000     | 0.5000     | 1/1/1/7
--------------------------------------------------------------------------------
Macro Avg (≥1 pos)                        | 0.7625     | 0.7250     | 0.7417     |
Macro Avg (≥10 pos)                       | 0.0000     | 0.0000     | 0.0000     |
================================================================================

Macro averages:
  - '≥1 pos': 4 entities with at least 1 positive case in GT
  - '≥10 pos': 0 entities with at least 10 positive cases in GT
  - 0 entities with no positive cases in GT were excluded from both averages
```

### JSON Output Structure

```json
{
  "entity_metrics": {
    "Pneumothorax": {
      "precision": 0.75,
      "recall": 0.6,
      "f1": 0.6667,
      "tp": 3,
      "fp": 1,
      "fn": 2,
      "tn": 4
    }
  },
  "macro_precision_any": 0.7625,
  "macro_recall_any": 0.725,
  "macro_f1_any": 0.7417,
  "macro_precision_10plus": 0.0,
  "macro_recall_10plus": 0.0,
  "macro_f1_10plus": 0.0,
  "entities_with_any_positives": ["Pneumothorax", "Pleural Effusion", "Cardiomegaly", "Rib Fracture"],
  "entities_with_10plus_positives": [],
  "entities_without_positives": [],
  "num_entities_any_positive": 4,
  "num_entities_10plus_positive": 0,
  "num_entities_excluded": 0,
  "evaluation_errors": []
}
```

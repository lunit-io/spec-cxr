# SPEC-CXR Evaluation Tool

A Python-based evaluation tool for comparing generated chest X-ray reports against reference reports using Large Language Models (LLMs). This tool provides structured evaluation of medical findings and differential diagnoses.

Paper: https://papers.miccai.org/miccai-2025/paper/3344_paper.pdf

## Prerequisites

- Python 3.8 or higher
- API access to either OpenAI or Anthropic (depending on your preferred model)

## Installation

1. **Clone the repository**:

   ```bash
   git clone <repository-url>
   cd spec-cxr
   ```

2. **Build the Docker image**:

   ```bash
   docker build -t spec_cxr_environment .
   ```

3. **Set up environment variables in `.env` file**:

   ```bash
   cp .env.example .env

   # For OpenAI models (gpt-4o, o3-mini, etc.)
   OPENAI_API_KEY=your_openai_api_key_here
   # For Anthropic models (claude-sonnet-4, etc.)
   ANTHROPIC_API_KEY=your_anthropic_api_key_here
   ```

4. **Run the Docker container**:

   ```bash
   docker run -it -v $(pwd):/workspace/spec-cxr -p 8888:8888 --gpus all --ipc host --name spec_cxr spec_cxr_environment:latest
   ```

## Usage

### Basic Example

Here's a simple script to evaluate a single pair of two chest X-ray reports. Run this inside the Docker container:

```python
from src.spec_cxr import SPECCXRMetric

# Reference report (ground truth)
ref_report = """Stable small right pneumothorax. Right-sided rib fracture is noted."""

# Predicted report (to be evaluated)
pred_report = """Small left pneumothorax. Mild cardiomegaly. No pleural effusions or acute skeletal findings."""

# Initialize the evaluator
evaluator = SPECCXRMetric()

# Evaluate the reports
evaluation_result = evaluator.evaluate(pred_report, ref_report)

# Print the results
print("Evaluation Results:")
print(f"Error Counts: {evaluation_result['error_counts']}")
if evaluation_result["error_message"]:
    print(f"Error Message: {evaluation_result['error_message']}")

print("\nDetailed Evaluation:")
for entity in evaluation_result["evaluation_result"]:
    print(f"Entity: {entity['entity']}")
    print(f"  Presence: {entity['presence']}")
    print(f"  Location: {entity['location']}")
    print(f"  Severity: {entity['severity']}")
    print(f"  Comparison: {entity['comparison']}")
    print()
```

#### Expected Output (details can vary depending on the model)

```
Evaluation Results:
Error Counts: 4

Detailed Evaluation:
Entity: Enlarged Cardiac Contour
  Presence: FP
  Location: not-available
  Severity: not-available
  Comparison: other

Entity: Rib Fracture
  Presence: FN
  Location: not-available
  Severity: not-available
  Comparison: missing-mentioned-comparison

Entity: Pneumothorax
  Presence: TP
  Location: not-aligned
  Severity: aligned
  Comparison: other
```

### Batch Evaluation with `run_evaluation.py`

For evaluating multiple report pairs from JSON files, use the `run_evaluation.py` script:

```bash
python run_evaluation.py --gt path/to/ground_truth.json --pred path/to/predictions.json --model gpt-4o
```

#### Parameters

- `--gt` (required): Path to the ground truth JSON file containing reference reports
- `--pred` (required): Path to the predictions JSON file containing generated reports to evaluate
- `--model` (optional): Model to use for evaluation (default: `gpt-4o`)
  - Supported models: `gpt-4o`, `o3-mini`, `claude-sonnet-4`, etc.

#### Input File Format

Both ground truth and prediction files should be JSON files with the following structure:

```json
[
  {
    "study_id": "study_001",
    "report": "Chest X-ray report text here..."
  },
  {
    "study_id": "study_002",
    "report": "Another chest X-ray report..."
  }
]
```

#### Output Files

The script generates several output files in the `outputs/` directory:

- `entity_level_evaluation_results.json`: Detailed entity-level evaluation results
- `entity_level_evaluation_results.csv`: Same results in CSV format for analysis
- `report_level_error_counts.json`: Summary of error counts per report

#### Example Usage

```bash
# Evaluate with default GPT-4o model
python run_evaluation.py --gt data/ground_truth.json --pred data/my_predictions.json

# Evaluate with Claude Sonnet 4
python run_evaluation.py --gt data/ground_truth.json --pred data/my_predictions.json --model claude-sonnet-4

# Evaluate with o3-mini model
python run_evaluation.py --gt data/ground_truth.json --pred data/my_predictions.json --model o3-mini
```

## Configuration

You can customize evaluation settings by modifying configuration files located in the `configs/` directory:

- `*_prompt.yaml`: Contains the prompt templates
- `finding.yaml`: Defines finding categories for evaluation
- `ddx.yaml`: Defines differential diagnosis categories

## Citation

```
@inproceedings{lee2025spec,
  title={SPEC-CXR: Advancing Clinical Safety Through Entity-Level Performance Evaluation of Chest X-ray Report Generation},
  author={Lee, Jung Oh and Cho, Junwoo and Kim, Junha and Dillard, Laurent and van Sonsbeek, Tom and Setio, Arnaud AA and Lee, Hyeonsoo and Yoo, Donggeun and Kim, Taesoo},
  booktitle={International Conference on Medical Image Computing and Computer-Assisted Intervention},
  pages={594--604},
  year={2025},
  organization={Springer}
}
```

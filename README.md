# SPEC-CXR Evaluation Tool

A Python-based evaluation tool for comparing predicted chest X-ray reports against reference reports using Large Language Models (LLMs). This tool provides structured evaluation of medical findings, differential diagnoses, and report quality.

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

3. **Set up environment variables**:

   ```bash
   # For OpenAI models (gpt-4o, o3-mini, etc.)
   OPENAI_API_KEY=your_openai_api_key_here

   # For Anthropic models (claude-sonnet-4, etc.)
   ANTHROPIC_API_KEY=your_anthropic_api_key_here
   ```

4. **Run the Docker container**:

   ```bash
   docker run -it -v $(pwd):/workspace -p 8888:8888 --gpus all --ipc host --name spec_cxr spec_cxr_environment:latest
   ```

## Usage

### Basic Example

Here's a simple script to evaluate two chest X-ray reports. Run this inside the Docker container:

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
print(f"Schema Validation Error: {evaluation_result['schema_validation_error']}")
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

### Expected Output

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

### Entity Level Score

Refer to `example/`.

## Configuration

You can customize evaluation settings by modifying configuration files located in the `configs/` directory:

- `*_prompt.yaml`: Contains the prompt templates
- `finding.yaml`: Defines finding categories for evaluation
- `ddx.yaml`: Defines differential diagnosis categories

## Dependencies

Key dependencies include:

- `openai>=1.52.0`: OpenAI API client
- `anthropic==0.51.0`: Anthropic API client
- `instructor==1.8.1`: Structured output generation
- `pydantic>=2.8.0`: Data validation
- `python-dotenv==0.21.0`: Environment variable management

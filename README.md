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

```bash
# Inside the Docker container
python example_usage.py
```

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

### Advanced Usage

#### Using Different Models

You can specify different models when initializing the evaluator:

```python
# Use GPT-4o (default)
evaluator = SPECCXRMetric(model_name="gpt-4o")

# Use Claude-3 Sonnet
evaluator = SPECCXRMetric(model_name="claude-sonnet-4-20250514")
```

#### Batch Evaluation

For evaluating multiple report pairs:

```python
from src.spec_cxr import SPECCXRMetric

evaluator = SPECCXRMetric()

# List of report pairs
report_pairs = [
    (pred_report_1, ref_report_1),
    (pred_report_2, ref_report_2),
    # ... more pairs
]

results = []
for pred, ref in report_pairs:
    result = evaluator.evaluate(pred, ref)
    results.append(result)

    # Print summary for each evaluation
    print(f"Report Pair {len(results)}:")
    print(f"  Error Counts: {result['error_counts']}")
    print(f"  Schema Validation Error: {result['schema_validation_error']}")
    print()
```

## Evaluation Metrics

The tool evaluates reports across several dimensions:

### Finding Categories

- **Presence**: True Positive (TP), False Positive (FP), True Negative (TN), False Negative (FN)
- **Location**: Whether the finding location is correctly identified
- **Severity**: Whether the severity assessment is accurate
- **Comparison**: Whether comparison with previous studies is appropriate

### Differential Diagnosis Categories

- Similar evaluation metrics for differential diagnoses mentioned in the reports

### Report Attributes

- Overall report quality and completeness
- Structured vs. unstructured format assessment

## Configuration

The tool uses configuration files located in the `configs/` directory:

- `prompt.yaml`: Contains the evaluation prompt template
- `finding.yaml`: Defines finding categories for evaluation
- `ddx.yaml`: Defines differential diagnosis categories

## Error Handling

The evaluation tool includes comprehensive error handling:

- **API Errors**: Handles network issues and API rate limits
- **Schema Validation**: Validates response structure from LLM
- **Missing API Keys**: Clear error messages for configuration issues

## Troubleshooting

### Common Issues

**Docker-related issues**:

- **Container won't start**: Make sure Docker is running and you have sufficient permissions
- **GPU not available**: Remove `--gpus all` flag if you don't have GPU support
- **Port conflicts**: Change the port mapping (e.g., `-p 9000:8888`) if port 8888 is already in use

**API-related issues**:

- **Missing API key**: Ensure your `.env` file contains the correct API keys
- **Rate limiting**: The tool handles rate limits automatically, but you may need to wait between requests
- **Model not available**: Check that your API account has access to the specified model

**Environment issues**:

- **Dependencies not found**: Rebuild the Docker image with `docker build -t spec_cxr_environment .`
- **Permission errors**: Make sure the mounted directory has proper permissions

## Dependencies

Key dependencies include:

- `openai>=1.52.0`: OpenAI API client
- `anthropic==0.51.0`: Anthropic API client
- `instructor==1.8.1`: Structured output generation
- `pydantic>=2.8.0`: Data validation
- `python-dotenv==0.21.0`: Environment variable management

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

\[Add your license information here\]

## Support

For issues and questions, please open an issue on the repository or contact the development team.

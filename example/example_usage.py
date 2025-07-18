#!/usr/bin/env python3
"""Example usage of the SPEC-CXR evaluation script.

This script demonstrates how to use spec_cxr_evaluation.py with sample data.
"""

import json

from spec_cxr_evaluation import evaluate_spec_cxr_pairs, print_results

from src.spec_cxr import SPECCXRMetric


def create_sample_data():
    """Create sample ground truth and prediction data for demonstration."""
    # Sample data with multiple report pairs
    sample_gt_data = [
        {
            "case_id": "case_001",
            "report": "Stable small right pneumothorax. Right-sided rib fracture is noted. No pleural effusions.",
        },
        {"case_id": "case_002", "report": "Mild cardiomegaly. Small left pleural effusion. No acute findings."},
        {
            "case_id": "case_003",
            "report": "Normal cardiac silhouette. Clear lungs. No pneumothorax or pleural effusion.",
        },
        {
            "case_id": "case_004",
            "report": "Large right pneumothorax. Multiple rib fractures on the right. Moderate pleural effusion.",
        },
        {"case_id": "case_005", "report": "Mild cardiomegaly. Small bilateral pleural effusions. No pneumothorax."},
    ]

    sample_pred_data = [
        {
            "case_id": "case_001",
            "report": "Small left pneumothorax. Mild cardiomegaly. No pleural effusions or acute skeletal findings.",
        },
        {"case_id": "case_002", "report": "Mild cardiomegaly. Small right pleural effusion. No acute findings."},
        {
            "case_id": "case_003",
            "report": "Normal cardiac silhouette. Clear lungs. No pneumothorax or pleural effusion.",
        },
        {
            "case_id": "case_004",
            "report": "Large right pneumothorax. Multiple rib fractures. Moderate pleural effusion.",
        },
        {"case_id": "case_005", "report": "Mild cardiomegaly. Small bilateral pleural effusions. No pneumothorax."},
    ]

    return sample_gt_data, sample_pred_data


def save_sample_data(gt_data, pred_data, gt_file="sample_gt.json", pred_file="sample_pred.json"):
    """Save sample data to JSON files."""
    with open(gt_file, "w") as f:
        json.dump(gt_data, f, indent=2)

    with open(pred_file, "w") as f:
        json.dump(pred_data, f, indent=2)

    print(f"Sample data saved to {gt_file} and {pred_file}")


def run_evaluation_example():
    """Run the evaluation example."""
    print("Creating sample data...")
    gt_data, pred_data = create_sample_data()

    # Save sample data
    save_sample_data(gt_data, pred_data)

    print("\nInitializing SPEC-CXR evaluator...")
    evaluator = SPECCXRMetric(model_name="gpt-4o")

    print("\nRunning evaluation...")
    results = evaluate_spec_cxr_pairs(gt_data, pred_data, evaluator)

    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print_results(results)

    # Save detailed results
    output_file = "sample_evaluation_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Detailed results saved to {output_file}")


def run_command_line_example():
    """Demonstrate command line usage."""
    print("\n" + "=" * 80)
    print("COMMAND LINE USAGE EXAMPLE")
    print("=" * 80)
    print("To run the evaluation from command line:")
    print()
    print("python spec_cxr_evaluation.py --gt sample_gt.json --pred sample_pred.json --output results.json")
    print()
    print("Optional arguments:")
    print("  --model: Specify the model to use (default: gpt-4o)")
    print("  --output: Save detailed results to JSON file")
    print()


if __name__ == "__main__":
    print("SPEC-CXR Evaluation Example")
    print("=" * 50)

    # Run the evaluation example
    run_evaluation_example()

    # Show command line usage
    run_command_line_example()

import argparse
import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import rootutils

root = rootutils.setup_root(__file__, indicator=".project_root", pythonpath=True)

from src.spec_cxr import SPECCXRMetric


def load_data(gt_file: str, pred_file: str) -> Tuple[List[Dict], List[Dict]]:
    """
    Load ground truth and prediction data from JSON files
    Expected format: list of dicts with 'case_id' and 'report' fields
    """
    with open(gt_file) as f:
        gt_data = json.load(f)

    with open(pred_file) as f:
        pred_data = json.load(f)

    return gt_data, pred_data


def extract_binary_labels_from_evaluation(evaluation_result: List[Dict[str, Any]]) -> Dict[str, str]:
    """Extract binary labels from SPECCXRMetric evaluation result Maps entity names to presence labels (TP, FP, TN,
    FN)"""
    binary_labels = {}
    for entity_eval in evaluation_result:
        entity_name = entity_eval["entity"]
        presence = entity_eval["presence"]
        binary_labels[entity_name] = presence
    return binary_labels


def calculate_metrics_for_entity(
    gt_labels: Dict[str, Dict[str, str]], pred_labels: Dict[str, Dict[str, str]], entity: str
) -> Dict[str, Any]:
    """Calculate precision, recall, and F1 score for a specific entity."""
    tp = fp = fn = tn = 0

    # Make sure we're only comparing on images that have both GT and pred
    common_case_ids = set(gt_labels.keys()) & set(pred_labels.keys())

    for case_id in common_case_ids:
        # Skip if entity is not in either GT or predictions
        if entity not in gt_labels[case_id] or entity not in pred_labels[case_id]:
            continue

        gt_val = gt_labels[case_id][entity]
        pred_val = pred_labels[case_id][entity]

        # Convert presence labels to binary
        gt_binary = gt_val in ["TP", "FP"]  # True if entity is present in GT
        pred_binary = pred_val in ["TP", "FP"]  # True if entity is present in prediction

        if gt_binary and pred_binary:  # True positive
            tp += 1
        elif not gt_binary and pred_binary:  # False positive
            fp += 1
        elif gt_binary and not pred_binary:  # False negative
            fn += 1
        else:  # True negative
            tn += 1

    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def evaluate_spec_cxr_pairs(gt_data: List[Dict], pred_data: List[Dict], evaluator: SPECCXRMetric) -> Dict[str, Any]:
    """Evaluate predictions against ground truth using SPECCXRMetric."""
    # First, check that all case_ids match between GT and predictions
    gt_ids = {item["case_id"] for item in gt_data}
    pred_ids = {item["case_id"] for item in pred_data}

    # Check for mismatches
    missing_in_pred = gt_ids - pred_ids
    missing_in_gt = pred_ids - gt_ids

    if missing_in_pred:
        print(f"Warning: {len(missing_in_pred)} case_ids in ground truth are missing in predictions")

    if missing_in_gt:
        print(f"Warning: {len(missing_in_gt)} case_ids in predictions are missing in ground truth")

    # Create mapping from case_id to report
    gt_reports = {item["case_id"]: item["report"] for item in gt_data}
    pred_reports = {item["case_id"]: item["report"] for item in pred_data}

    # Evaluate each pair and extract binary labels
    gt_labels = {}
    pred_labels = {}
    evaluation_errors = []

    common_case_ids = gt_ids & pred_ids

    print(f"Evaluating {len(common_case_ids)} report pairs...")

    for i, case_id in enumerate(common_case_ids):
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(common_case_ids)} pairs...")

        try:
            gt_report = gt_reports[case_id]
            pred_report = pred_reports[case_id]

            # Evaluate using SPECCXRMetric
            evaluation_result = evaluator.evaluate(pred_report, gt_report)

            # Extract binary labels from evaluation result
            gt_binary_labels = extract_binary_labels_from_evaluation(evaluation_result["evaluation_result"])
            pred_binary_labels = extract_binary_labels_from_evaluation(evaluation_result["evaluation_result"])

            gt_labels[case_id] = gt_binary_labels
            pred_labels[case_id] = pred_binary_labels

        except Exception as e:
            print(f"Error evaluating case_id {case_id}: {str(e)}")
            evaluation_errors.append((case_id, str(e)))
            continue

    if evaluation_errors:
        print(f"Encountered {len(evaluation_errors)} evaluation errors")

    # Find all unique entities
    all_entities = set()
    for image_data in gt_labels.values():
        all_entities.update(image_data.keys())

    # Calculate metrics for each entity
    results = {}
    entities_with_any_positives = []  # At least 1 positive case
    entities_with_10plus_positives = []  # At least 10 positive cases
    entities_without_positives = []  # No positive cases

    for entity in all_entities:
        metrics = calculate_metrics_for_entity(gt_labels, pred_labels, entity)
        results[entity] = metrics

        positive_count = metrics["tp"] + metrics["fn"]

        if positive_count >= 10:
            entities_with_10plus_positives.append(entity)
            entities_with_any_positives.append(entity)
        elif positive_count > 0:
            entities_with_any_positives.append(entity)
        else:
            entities_without_positives.append(entity)

    # Calculate macro averages for entities with any positive cases (>= 1)
    if entities_with_any_positives:
        macro_precision_any = np.mean([results[entity]["precision"] for entity in entities_with_any_positives])
        macro_recall_any = np.mean([results[entity]["recall"] for entity in entities_with_any_positives])
        macro_f1_any = np.mean([results[entity]["f1"] for entity in entities_with_any_positives])
    else:
        macro_precision_any = macro_recall_any = macro_f1_any = 0.0

    # Calculate macro averages for entities with at least 10 positive cases
    if entities_with_10plus_positives:
        macro_precision_10plus = np.mean([results[entity]["precision"] for entity in entities_with_10plus_positives])
        macro_recall_10plus = np.mean([results[entity]["recall"] for entity in entities_with_10plus_positives])
        macro_f1_10plus = np.mean([results[entity]["f1"] for entity in entities_with_10plus_positives])
    else:
        macro_precision_10plus = macro_recall_10plus = macro_f1_10plus = 0.0

    return {
        "entity_metrics": results,
        "macro_precision_any": macro_precision_any,
        "macro_recall_any": macro_recall_any,
        "macro_f1_any": macro_f1_any,
        "macro_precision_10plus": macro_precision_10plus,
        "macro_recall_10plus": macro_recall_10plus,
        "macro_f1_10plus": macro_f1_10plus,
        "entities_with_any_positives": entities_with_any_positives,
        "entities_with_10plus_positives": entities_with_10plus_positives,
        "entities_without_positives": entities_without_positives,
        "num_entities_any_positive": len(entities_with_any_positives),
        "num_entities_10plus_positive": len(entities_with_10plus_positives),
        "num_entities_excluded": len(entities_without_positives),
        "evaluation_errors": evaluation_errors,
    }


def print_results(results: Dict[str, Any]):
    """Pretty print evaluation results."""
    print("\nSPEC-CXR Evaluation Results:")
    print("=" * 80)
    print(f"{'Entity':<40} | {'Precision':<10} | {'Recall':<10} | {'F1':<10} | {'TP/FP/FN/TN'}")
    print("-" * 80)

    # Sort entities by F1 score
    sorted_entities = sorted(results["entity_metrics"].items(), key=lambda x: x[1]["f1"], reverse=True)

    entities_without_positives = set(results.get("entities_without_positives", []))

    for entity, metrics in sorted_entities:
        confusion_stats = f"{metrics['tp']}/{metrics['fp']}/{metrics['fn']}/{metrics['tn']}"
        # Add asterisk for entities excluded from averaging
        entity_display = entity[:37] + "*" if entity in entities_without_positives else entity[:38]
        print(
            f"{entity_display:<40} | {metrics['precision']:.4f}     | {metrics['recall']:.4f}     | {metrics['f1']:.4f}     | {confusion_stats}"  # noqa: E501
        )

    print("-" * 80)
    print(
        f"{'Macro Avg (≥1 pos)':<40} | {results['macro_precision_any']:.4f}     | {results['macro_recall_any']:.4f}     | {results['macro_f1_any']:.4f}     |"  # noqa: E501
    )
    print(
        f"{'Macro Avg (≥10 pos)':<40} | {results['macro_precision_10plus']:.4f}     | {results['macro_recall_10plus']:.4f}     | {results['macro_f1_10plus']:.4f}     |"  # noqa: E501
    )
    print("=" * 80)

    # Show summary of averaging
    num_any_positive = results.get("num_entities_any_positive", 0)
    num_10plus_positive = results.get("num_entities_10plus_positive", 0)
    num_excluded = results.get("num_entities_excluded", 0)

    print("\nMacro averages:")
    print(f"  - '≥1 pos': {num_any_positive} entities with at least 1 positive case in GT")
    print(f"  - '≥10 pos': {num_10plus_positive} entities with at least 10 positive cases in GT")

    if num_excluded > 0:
        print(
            f"  - {num_excluded} entities with no positive cases in GT were excluded from both averages (marked with *)"
        )
        excluded_entities = results.get("entities_without_positives", [])
        if excluded_entities:
            print(f"    Excluded entities: {', '.join(excluded_entities)}")

    # Show evaluation errors if any
    evaluation_errors = results.get("evaluation_errors", [])
    if evaluation_errors:
        print(f"\nEvaluation Errors ({len(evaluation_errors)}):")
        for case_id, error in evaluation_errors[:5]:  # Show first 5 errors
            print(f"  - {case_id}: {error}")
        if len(evaluation_errors) > 5:
            print(f"  ... and {len(evaluation_errors) - 5} more errors")
    print()


def main():
    parser = argparse.ArgumentParser(description="Evaluate SPEC-CXR predictions against ground truth")
    parser.add_argument("--gt", required=True, help="Path to ground truth JSON file")
    parser.add_argument("--pred", required=True, help="Path to predictions JSON file")
    parser.add_argument("--output", help="Path to save detailed results as JSON (optional)")
    parser.add_argument("--model", default="gpt-4o", help="Model to use for evaluation (default: gpt-4o)")

    args = parser.parse_args()

    # Load data
    gt_data, pred_data = load_data(args.gt, args.pred)

    # Initialize evaluator
    evaluator = SPECCXRMetric(model_name=args.model)

    # Evaluate
    results = evaluate_spec_cxr_pairs(gt_data, pred_data, evaluator)

    # Print results
    print_results(results)

    # Save detailed results
    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Detailed results saved to {args.output}")


if __name__ == "__main__":
    main()

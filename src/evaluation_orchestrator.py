from typing import Any, Dict, List, Tuple

import tqdm

from .metrics_calculator import MetricsCalculator
from .spec_cxr import SPECCXRMetric


class EvaluationOrchestrator:
    """Orchestrates the evaluation process using SPECCXRMetric and metrics calculation."""

    def __init__(self, model_name: str = "gpt-4o"):
        """Initialize the evaluation orchestrator.

        Args:
            model_name: Name of the model to use for evaluation
        """
        self.evaluator = SPECCXRMetric(model_name=model_name)
        self.metrics_calculator = MetricsCalculator()

    def prepare_data_mappings(
        self, gt_data: List[Dict], pred_data: List[Dict]
    ) -> Tuple[Dict[str, str], Dict[str, str], set]:
        """Prepare data mappings and find common study IDs.

        Args:
            gt_data: Ground truth data
            pred_data: Prediction data

        Returns:
            Tuple of (gt_reports_map, pred_reports_map, common_study_ids)
        """
        # Create mapping from study_id to report
        gt_reports = {item["study_id"]: item["report"] for item in gt_data}
        pred_reports = {item["study_id"]: item["report"] for item in pred_data}

        # Find common study IDs
        gt_ids = set(gt_reports.keys())
        pred_ids = set(pred_reports.keys())
        common_study_ids = gt_ids & pred_ids

        return gt_reports, pred_reports, common_study_ids

    def _aggregate_error_breakdowns(self, error_breakdowns: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate error breakdowns from multiple evaluations.

        Args:
            error_breakdowns: List of error breakdown dictionaries from individual evaluations

        Returns:
            Dictionary with aggregated error counts
        """
        aggregated = {
            "total_errors": 0,
            "error_breakdown": {"presence": {}, "location": {}, "severity": {}, "comparison": {}},
        }

        for breakdown in error_breakdowns:
            # Add to total errors
            aggregated["total_errors"] += breakdown.get("total_errors", 0)

            # Aggregate error breakdown by category
            for category, errors in breakdown.get("error_breakdown", {}).items():
                if category not in aggregated["error_breakdown"]:
                    aggregated["error_breakdown"][category] = {}

                for error_type, count in errors.items():
                    if error_type not in aggregated["error_breakdown"][category]:
                        aggregated["error_breakdown"][category][error_type] = 0
                    aggregated["error_breakdown"][category][error_type] += count

        return aggregated

    def evaluate_single_pair(self, pred_report: str, ref_report: str) -> Tuple[Dict[str, str], Dict[str, Any]]:
        """Evaluate a single prediction-reference report pair.

        Args:
            pred_report: Predicted report text
            ref_report: Reference report text

        Returns:
            Tuple of (labels_dict, full_evaluation_result)

        Raises:
            Exception: If evaluation fails
        """
        report_level_result = self.evaluator.evaluate(pred_report, ref_report)
        labels = self.metrics_calculator.extract_binary_labels_from_evaluation(report_level_result["evaluation_result"])
        return labels, report_level_result

    def evaluate_all_pairs(self, gt_data: List[Dict], pred_data: List[Dict]) -> Dict[str, Any]:
        """Evaluate all prediction-reference pairs and calculate metrics.

        Args:
            gt_data: Ground truth data
            pred_data: Prediction data

        Returns:
            Complete evaluation results including metrics and error information
        """
        # Prepare data mappings
        gt_reports, pred_reports, common_study_ids = self.prepare_data_mappings(gt_data, pred_data)

        # Evaluate each pair and extract presence labels
        labels = {}
        evaluation_errors = []
        all_error_breakdowns = []
        report_level_error_counts = {}

        print(f"Evaluating {len(common_study_ids)} report pairs with {self.evaluator.model_name}...")

        for study_id in tqdm.tqdm(common_study_ids):
            try:
                gt_report = gt_reports[study_id]
                pred_report = pred_reports[study_id]

                # Evaluate using SPECCXRMetric and extract labels
                labels[study_id], full_result = self.evaluate_single_pair(pred_report, gt_report)

                # Collect error breakdown if available
                if full_result.get("error_breakdown"):
                    all_error_breakdowns.append(full_result["error_breakdown"])
                    # Store per-pair error counts with reports and flattened structure
                    error_breakdown = full_result.get("error_breakdown", {})
                    report_level_error_counts[study_id] = {
                        "gt_report": gt_report,
                        "pred_report": pred_report,
                        "total_errors": error_breakdown.get("total_errors", 0),
                        "error_breakdown": error_breakdown.get("error_breakdown", {}),
                    }

            except Exception as e:
                print(f"Error evaluating study_id {study_id}: {str(e)}")
                evaluation_errors.append((study_id, str(e)))
                continue

        if evaluation_errors:
            print(f"Encountered {len(evaluation_errors)} evaluation errors")

        # Calculate all metrics
        metrics_results = {}
        metrics_results["entity_level_evaluation_results"] = self.metrics_calculator.calculate_all_entity_metrics(
            labels
        )

        # Add evaluation errors to results
        metrics_results["evaluation_errors"] = evaluation_errors

        # Aggregate error counts across all evaluations
        if all_error_breakdowns:
            aggregated_errors = self._aggregate_error_breakdowns(all_error_breakdowns)
            metrics_results["aggregated_error_counts"] = aggregated_errors

        # Add per-pair error counts
        if report_level_error_counts:
            metrics_results["report_level_error_counts"] = report_level_error_counts

        return metrics_results

    def evaluate_with_data_validation(self, gt_data: List[Dict], pred_data: List[Dict]) -> Dict[str, Any]:
        """Evaluate with data validation and consistency checks.

        Args:
            gt_data: Ground truth data
            pred_data: Prediction data

        Returns:
            Complete evaluation results
        """
        # Check data consistency
        gt_ids = {item["study_id"] for item in gt_data}
        pred_ids = {item["study_id"] for item in pred_data}

        # Check for mismatches
        missing_in_pred = gt_ids - pred_ids
        missing_in_gt = pred_ids - gt_ids

        if missing_in_pred:
            print(f"Warning: {len(missing_in_pred)} study_ids in ground truth are missing in predictions")

        if missing_in_gt:
            print(f"Warning: {len(missing_in_gt)} study_ids in predictions are missing in ground truth")

        # Perform evaluation
        return self.evaluate_all_pairs(gt_data, pred_data)

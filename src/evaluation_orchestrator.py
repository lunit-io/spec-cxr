import multiprocessing as mp
from typing import Any, Dict, List, Tuple

import tqdm

from .metrics_calculator import MetricsCalculator
from .spec_cxr import SPECCXRMetric

# Global worker instances to avoid recreation overhead
_worker_evaluator = None
_worker_metrics_calculator = None


def _initialize_worker(model_name: str):
    """Initialize worker with evaluator and metrics calculator instances.

    Args:
        model_name: Name of the model to use for evaluation
    """
    global _worker_evaluator, _worker_metrics_calculator
    _worker_evaluator = SPECCXRMetric(model_name=model_name)
    _worker_metrics_calculator = MetricsCalculator()


def _evaluate_single_study_worker(args: Tuple[str, str, str]) -> Tuple[str, Dict[str, Any]]:
    """Worker function for multiprocessing evaluation of a single study.

    Args:
        args: Tuple of (study_id, pred_report, gt_report)

    Returns:
        Tuple of (study_id, result_dict) where result_dict contains labels and full_result
    """
    study_id, pred_report, gt_report = args

    try:
        # Use pre-initialized instances
        report_level_result = _worker_evaluator.evaluate(pred_report, gt_report)
        labels = _worker_metrics_calculator.extract_binary_labels_from_evaluation(
            report_level_result["evaluation_result"]
        )

        return study_id, {"success": True, "labels": labels, "full_result": report_level_result, "error": None}

    except Exception as e:
        return study_id, {"success": False, "labels": None, "full_result": None, "error": str(e)}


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

    def _process_evaluation_results(
        self, results: List[Tuple[str, Dict[str, Any]]], gt_reports: Dict[str, str], pred_reports: Dict[str, str]
    ) -> Tuple[Dict[str, Dict[str, str]], List[Tuple[str, str]], List[Dict[str, Any]], Dict[str, Any]]:
        """Process evaluation results and extract labels, errors, and breakdowns.

        Args:
            results: List of (study_id, result_dict) tuples from evaluation
            gt_reports: Mapping of study_id to ground truth reports
            pred_reports: Mapping of study_id to prediction reports

        Returns:
            Tuple of (labels, evaluation_errors, all_error_breakdowns, report_level_error_counts)
        """
        labels = {}
        evaluation_errors = []
        all_error_breakdowns = []
        report_level_error_counts = {}

        for study_id, result in results:
            if result["success"]:
                labels[study_id] = result["labels"]
                full_result = result["full_result"]

                # Collect error breakdown if available
                if full_result.get("error_breakdown"):
                    all_error_breakdowns.append(full_result["error_breakdown"])
                    # Store per-pair error counts with reports and flattened structure
                    error_breakdown = full_result.get("error_breakdown", {})
                    report_level_error_counts[study_id] = {
                        "gt_report": gt_reports[study_id],
                        "pred_report": pred_reports[study_id],
                        "total_errors": error_breakdown.get("total_errors", 0),
                        "error_breakdown": error_breakdown.get("error_breakdown", {}),
                    }
            else:
                print(f"Error evaluating study_id {study_id}: {result['error']}")
                evaluation_errors.append((study_id, result["error"]))

        return labels, evaluation_errors, all_error_breakdowns, report_level_error_counts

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

    def evaluate_all_pairs(
        self, gt_data: List[Dict], pred_data: List[Dict], num_processes: int = None
    ) -> Dict[str, Any]:
        """Evaluate all prediction-reference pairs and calculate metrics using multiprocessing.

        Args:
            gt_data: Ground truth data
            pred_data: Prediction data
            num_processes: Number of processes to use. If None, uses CPU count.

        Returns:
            Complete evaluation results including metrics and error information
        """
        # Prepare data mappings
        gt_reports, pred_reports, common_study_ids = self.prepare_data_mappings(gt_data, pred_data)

        print(f"Evaluating {len(common_study_ids)} report pairs with {self.evaluator.model_name}...")

        # Run evaluations using multiprocessing or sequential processing
        if num_processes is not None:
            # Multiprocessing
            worker_args = [(study_id, pred_reports[study_id], gt_reports[study_id]) for study_id in common_study_ids]

            with mp.Pool(
                processes=num_processes, initializer=_initialize_worker, initargs=(self.evaluator.model_name,)
            ) as pool:
                results = list(
                    tqdm.tqdm(
                        pool.imap(_evaluate_single_study_worker, worker_args),
                        total=len(worker_args),
                        desc="Evaluating reports",
                    )
                )
        else:
            # Sequential processing
            results = []
            for study_id in tqdm.tqdm(common_study_ids, desc="Evaluating reports"):
                try:
                    result = self.evaluate_single_pair(pred_reports[study_id], gt_reports[study_id])
                    results.append(
                        (study_id, {"success": True, "labels": result[0], "full_result": result[1], "error": None})
                    )
                except Exception as e:
                    results.append((study_id, {"success": False, "labels": None, "full_result": None, "error": str(e)}))

        # Process results using shared logic
        labels, evaluation_errors, all_error_breakdowns, report_level_error_counts = self._process_evaluation_results(
            results, gt_reports, pred_reports
        )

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

    def evaluate_with_data_validation(
        self, gt_data: List[Dict], pred_data: List[Dict], num_processes: int = None
    ) -> Dict[str, Any]:
        """Evaluate with data validation and consistency checks.

        Args:
            gt_data: Ground truth data
            pred_data: Prediction data
            num_processes: Number of processes to use. If multiprocessing is enabled, uses CPU count - 1.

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
        return self.evaluate_all_pairs(gt_data, pred_data, num_processes=num_processes)

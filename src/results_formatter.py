import csv
import json
import os
from typing import Any, Dict


class ResultsFormatter:
    """Handles formatting and output of evaluation results."""

    @staticmethod
    def print_evaluation_results(results: Dict[str, Any]) -> None:
        """Pretty print evaluation results in a formatted table.

        Args:
            results: Dictionary containing evaluation results
        """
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
                f"{entity_display:<40} | {metrics['precision']:.4f}     | "
                f"{metrics['recall']:.4f}     | {metrics['f1']:.4f}     | {confusion_stats}"
            )

        print("-" * 80)
        print(
            f"{'Macro Avg (≥1 pos)':<40} | {results['macro_precision_any']:.4f}     | "
            f"{results['macro_recall_any']:.4f}     | {results['macro_f1_any']:.4f}     |"
        )
        print(
            f"{'Macro Avg (≥10 pos)':<40} | {results['macro_precision_10plus']:.4f}     | "
            f"{results['macro_recall_10plus']:.4f}     | {results['macro_f1_10plus']:.4f}     |"
        )
        print("=" * 80)

    @staticmethod
    def print_summary_statistics(results: Dict[str, Any]) -> None:
        """Print summary statistics about the evaluation.

        Args:
            results: Dictionary containing evaluation results
        """
        num_any_positive = results.get("num_entities_any_positive", 0)
        num_10plus_positive = results.get("num_entities_10plus_positive", 0)
        num_excluded = results.get("num_entities_excluded", 0)

        print("\nMacro averages:")
        print(f"  - '≥1 pos': {num_any_positive} entities with at least 1 positive case in GT")
        print(f"  - '≥10 pos': {num_10plus_positive} entities with at least 10 positive cases in GT")

        if num_excluded > 0:
            print(
                f"  - {num_excluded} entities with no positive cases in GT were excluded from both averages (marked with *)"  # noqa: E501
            )
            excluded_entities = results.get("entities_without_positives", [])
            if excluded_entities:
                print(f"    Excluded entities: {', '.join(excluded_entities)}")

    @staticmethod
    def print_evaluation_errors(results: Dict[str, Any]) -> None:
        """Print evaluation errors if any occurred.

        Args:
            results: Dictionary containing evaluation results
        """
        evaluation_errors = results.get("evaluation_errors", [])
        if evaluation_errors:
            print(f"\nEvaluation Errors ({len(evaluation_errors)}):")
            for case_id, error in evaluation_errors[:5]:  # Show first 5 errors
                print(f"  - {case_id}: {error}")
            if len(evaluation_errors) > 5:
                print(f"  ... and {len(evaluation_errors) - 5} more errors")
        print()

    @staticmethod
    def print_complete_results(results: Dict[str, Any]) -> None:
        """Print complete formatted results including table, summary, and errors.

        Args:
            results: Dictionary containing evaluation results
        """
        ResultsFormatter.print_evaluation_results(results)
        ResultsFormatter.print_summary_statistics(results)
        ResultsFormatter.print_evaluation_errors(results)

    @staticmethod
    def save_results_to_json(results: Dict[str, Any], output_path: str) -> None:
        """Save detailed results to a JSON file.

        Args:
            results: Dictionary containing evaluation results
            output_path: Path where to save the JSON file
        """
        # Ensure output directory exists
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(results, f, indent=4)

        print(f"Result JSON file saved to {output_path}")

    @staticmethod
    def save_results_to_csv(results: Dict[str, Any], output_path: str) -> None:
        """Save entity-level results to a CSV file.

        Args:
            results: Dictionary containing evaluation results
            output_path: Path where to save the CSV file
        """
        # Ensure output directory exists
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # Sort entities by F1 score (same as print_evaluation_results)
        sorted_entities = sorted(results["entity_metrics"].items(), key=lambda x: x[1]["f1"], reverse=True)

        with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
            fieldnames = ["Entity", "Precision", "Recall", "F1", "TP", "FP", "FN", "TN"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            # Write header
            writer.writeheader()

            # Write entity data
            for entity, metrics in sorted_entities:
                writer.writerow(
                    {
                        "Entity": entity,
                        "Precision": f"{metrics['precision']:.4f}",
                        "Recall": f"{metrics['recall']:.4f}",
                        "F1": f"{metrics['f1']:.4f}",
                        "TP": metrics["tp"],
                        "FP": metrics["fp"],
                        "FN": metrics["fn"],
                        "TN": metrics["tn"],
                    }
                )

            # Add macro averages as separate rows
            writer.writerow(
                {
                    "Entity": "Macro Avg (≥1 pos)",
                    "Precision": f"{results['macro_precision_any']:.4f}",
                    "Recall": f"{results['macro_recall_any']:.4f}",
                    "F1": f"{results['macro_f1_any']:.4f}",
                    "TP": "",
                    "FP": "",
                    "FN": "",
                    "TN": "",
                }
            )

            writer.writerow(
                {
                    "Entity": "Macro Avg (≥10 pos)",
                    "Precision": f"{results['macro_precision_10plus']:.4f}",
                    "Recall": f"{results['macro_recall_10plus']:.4f}",
                    "F1": f"{results['macro_f1_10plus']:.4f}",
                    "TP": "",
                    "FP": "",
                    "FN": "",
                    "TN": "",
                }
            )

        print(f"Entity-level results saved to CSV: {output_path}")

    @staticmethod
    def create_results_summary(results: Dict[str, Any]) -> Dict[str, Any]:
        """Create a concise summary of the results.

        Args:
            results: Dictionary containing evaluation results

        Returns:
            Dictionary with summarized results
        """
        summary = {
            "macro_metrics": {
                "any_positive": {
                    "precision": results.get("macro_precision_any", 0.0),
                    "recall": results.get("macro_recall_any", 0.0),
                    "f1": results.get("macro_f1_any", 0.0),
                    "num_entities": results.get("num_entities_any_positive", 0),
                },
                "10plus_positive": {
                    "precision": results.get("macro_precision_10plus", 0.0),
                    "recall": results.get("macro_recall_10plus", 0.0),
                    "f1": results.get("macro_f1_10plus", 0.0),
                    "num_entities": results.get("num_entities_10plus_positive", 0),
                },
            },
            "entity_counts": {
                "total_entities": len(results.get("entity_metrics", {})),
                "entities_with_any_positives": results.get("num_entities_any_positive", 0),
                "entities_with_10plus_positives": results.get("num_entities_10plus_positive", 0),
                "entities_excluded": results.get("num_entities_excluded", 0),
            },
            "evaluation_info": {
                "num_errors": len(results.get("evaluation_errors", [])),
                "has_errors": len(results.get("evaluation_errors", [])) > 0,
            },
        }

        return summary

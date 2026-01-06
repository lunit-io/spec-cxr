import argparse
import multiprocessing as mp

import rootutils

root = rootutils.setup_root(__file__, indicator=".project_root", pythonpath=True)

from src.data_loader import DataLoader
from src.evaluation_orchestrator import EvaluationOrchestrator
from src.results_formatter import ResultsFormatter


def main():
    parser = argparse.ArgumentParser(description="Evaluate SPEC-CXR predictions against ground truth")
    parser.add_argument("--gt", required=True, help="Path to ground truth JSON file")
    parser.add_argument("--pred", required=True, help="Path to predictions JSON file")
    parser.add_argument("--model", default="gpt-4o", help="Model to use for evaluation (default: gpt-4o)")
    parser.add_argument("--multiprocess", action="store_true", help="Enable multiprocessing for evaluation")

    args = parser.parse_args()

    # Load data using DataLoader
    data_loader = DataLoader()
    gt_data, pred_data = data_loader.load_evaluation_data(args.gt, args.pred)

    # Initialize evaluation orchestrator
    orchestrator = EvaluationOrchestrator(model_name=args.model)

    # Determine number of processes to use
    num_processes = mp.cpu_count() - 1 if args.multiprocess else None

    # Evaluate all pairs
    results = orchestrator.evaluate_with_data_validation(gt_data, pred_data, num_processes=num_processes)

    # Format and print results
    formatter = ResultsFormatter()
    formatter.print_complete_results(results["entity_level_evaluation_results"])

    # Save entity-level evaluation results
    entity_level_path = "outputs/entity_level_evaluation_results.json"
    formatter.save_results_to_json(results["entity_level_evaluation_results"], entity_level_path)

    # Save entity-level results to CSV
    entity_level_csv_path = "outputs/entity_level_evaluation_results.csv"
    formatter.save_results_to_csv(results["entity_level_evaluation_results"], entity_level_csv_path)

    # Save report-level error counts
    report_level_path = "outputs/report_level_error_counts.json"
    formatter.save_results_to_json(results["report_level_error_counts"], report_level_path)


if __name__ == "__main__":
    main()

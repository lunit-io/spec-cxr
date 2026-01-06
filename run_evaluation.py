import argparse

import rootutils

root = rootutils.setup_root(__file__, indicator=".project_root", pythonpath=True)

from src.data_loader import DataLoader
from src.evaluation_orchestrator import EvaluationOrchestrator
from src.results_formatter import ResultsFormatter


def main():
    parser = argparse.ArgumentParser(description="Evaluate SPEC-CXR predictions against ground truth")
    parser.add_argument("--gt", required=True, help="Path to ground truth JSON file")
    parser.add_argument("--pred", required=True, help="Path to predictions JSON file")
    parser.add_argument(
        "--output", default="evaluation_results.json", help="File name to save detailed results as JSON"
    )
    parser.add_argument("--model", default="gpt-4o", help="Model to use for evaluation (default: gpt-4o)")

    args = parser.parse_args()

    # Load data using DataLoader
    data_loader = DataLoader()
    gt_data, pred_data = data_loader.load_evaluation_data(args.gt, args.pred)

    # Initialize evaluation orchestrator
    orchestrator = EvaluationOrchestrator(model_name=args.model)

    # Evaluate all pairs
    results = orchestrator.evaluate_with_data_validation(gt_data, pred_data)

    # Format and print results
    formatter = ResultsFormatter()
    formatter.print_complete_results(results)

    # Save detailed results
    if args.output:
        output_path = f"outputs/{args.output}"
        formatter.save_results_to_json(results, output_path)


if __name__ == "__main__":
    main()

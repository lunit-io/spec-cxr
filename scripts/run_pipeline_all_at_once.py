#!/usr/bin/env python
import os
import sys
import argparse
import rootutils

rootutils.setup_root(__file__, indicator=".project_root", pythonpath=True)

from src.data.loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.extraction.extract_and_evaluate import run_extract_and_evaluate
from src.evaluation.error_counter import process_error_files
from src.evaluation.correlation import calculate_tau_correlation

def get_arguments():
    parser = argparse.ArgumentParser(description="Run all-at-once pipeline with configurable parameters.")
    parser.add_argument("--gt_target_dir", default="data/processed/gt_reports", help="Ground truth reports directory")
    parser.add_argument("--gt_saving_dir", default="data/processed/gt_reports_entities", help="Ground truth extraction output directory")
    parser.add_argument("--candidate_target_dir", default="data/processed/candidate_reports", help="Candidate reports directory")
    parser.add_argument("--candidate_saving_dir", default="data/processed/candidate_reports_entities", help="Candidate extraction output directory")
    parser.add_argument("--pair_list", default="data/metadata/pair_list.json", help="Pair list JSON file")
    parser.add_argument("--eval_saving_dir", default="data/outputs/eval_results", help="Evaluation output directory")
    parser.add_argument("--extract_eval_prompt", default="extract_and_evaluate.txt", help="Prompt filename for extraction and evaluation")
    parser.add_argument("--extract_eval_model", default="gpt-4o", help="Model to use for extraction and evaluation")
    parser.add_argument("--run_suffix", default="", help="Suffix for saving folder")
    return parser.parse_args()

def preprocess_data():
    data = DataLoader.load_rexval_reports()
    preprocessor = DataPreprocessor(data, gt_entities_dir=args.gt_saving_dir, candidate_entities_dir=args.candidate_saving_dir, eval_saving_dir=args.eval_saving_dir)
    preprocessor.process_reports()
    

def extract_and_evaluate(pair_list_path, saving_dir, prompt_filename, model_to_use):
    run_extract_and_evaluate(pair_list_path, saving_dir, prompt_filename, model_to_use)

def count_errors(eval_dir, categories_dir):
    process_error_files(eval_dir, categories_dir)

def calculate_correlation(eval_dir):
    calculate_tau_correlation('data/raw/rexval/6_valid_raters_per_rater_error_categories.csv', 
                              os.path.join(eval_dir, 'error_count.csv'),
                              eval_dir)

if __name__ == '__main__':
    args = get_arguments()
    # Append run_suffix if provided
    if args.run_suffix:
        args.eval_saving_dir = os.path.join(args.eval_saving_dir, args.run_suffix)
    preprocess_data()
    extract_and_evaluate(pair_list_path=args.pair_list, saving_dir=args.eval_saving_dir,
                         prompt_filename=args.extract_eval_prompt, model_to_use=args.extract_eval_model)
    count_errors(eval_dir=args.eval_saving_dir, categories_dir=os.environ.get("CATEGORIES_DIR", "configs/categories"))
    calculate_correlation(eval_dir=args.eval_saving_dir)
    # Save the configuration for reproducibility
    import json
    config = vars(args)
    config["CATEGORIES_DIR"] = os.environ.get("CATEGORIES_DIR", "configs/categories")
    config_path = os.path.join(args.eval_saving_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Configuration saved to {config_path}")
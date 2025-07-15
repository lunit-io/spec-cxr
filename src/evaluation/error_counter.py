# Error counting functionality
import os
import json
import pandas as pd
from src.utils.import_category import _make_category_list

def count_errors(eval_json, only_presence_entities):
    """
    Count the number of errors in the evaluation result.
    """
    error_counts = {
        "FP": 0,
        "FN": 0,
        "not_aligned_location": 0,
        "not_aligned_severity": 0,
        "adding-unmentioned-comparison": 0,
        "missing-mentioned-comparison": 0
    }
    
    for entity in eval_json.get("entities", []):
        if entity.get("entity") in only_presence_entities:
            if entity.get("presence") == "FP":
                error_counts["FP"] += 1
            elif entity.get("presence") == "FN":
                error_counts["FN"] += 1
            continue

        if entity.get("presence") == "FP":
            error_counts["FP"] += 1
        elif entity.get("presence") == "FN":
            error_counts["FN"] += 1
        if entity.get("location") == "not-aligned":
            error_counts["not_aligned_location"] += 1
        if entity.get("severity") == "not-aligned":
            error_counts["not_aligned_severity"] += 1
        if entity.get("comparison") == "adding-unmentioned-comparison":
            error_counts["adding-unmentioned-comparison"] += 1
        if entity.get("comparison") == "missing-mentioned-comparison":
            error_counts["missing-mentioned-comparison"] += 1

    total_errors = sum(error_counts.values())
    return total_errors

def process_error_files(eval_dir, categories_dir, exclude_ddx_attribute=False):
    """
    Process all evaluation JSON files in eval_dir and save error counts to a CSV.
    """
    eval_results = os.listdir(eval_dir)
    eval_paths = [os.path.join(eval_dir, f) for f in eval_results]

    if exclude_ddx_attribute:
        # Set ddx list to only presence entities
        only_presence_entities = _make_category_list(categories_dir + '/ddx_category.txt')
    else:
        only_presence_entities = []

    total_errors_list = []
    for eval_path in eval_paths:
        if not eval_path.endswith('.txt') or os.path.basename(eval_path).startswith('_'):
            continue
        with open(eval_path, 'r') as f:
            eval_json = json.load(f)
        basename_parts = os.path.basename(eval_path).split('_')
        gt_report = basename_parts[0]
        candidate_report = basename_parts[1].replace('.txt', '')
        total_error = count_errors(eval_json, only_presence_entities)
        total_errors_list.append({
            'gt_report': gt_report,
            'candidate_report': candidate_report,
            'total_error': total_error
        })

    # Derive suffix based on exclude_ddx_attribute flag
    suffix = "_ddx" if exclude_ddx_attribute else ""
    total_errors_df = pd.DataFrame(total_errors_list)
    total_errors_df.to_csv(os.path.join(eval_dir, f'error_count{suffix}.csv'), index=False)
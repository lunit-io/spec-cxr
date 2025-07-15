#!/usr/bin/env python
# Script to create reports and metadata

import pandas as pd
import os
import json

REPORT_TYPES = ['radgraph', 'bertscore', 's_emb', 'bleu']

def run_preprocessing_rexval():
    rexval_reports = pd.read_csv('data/raw/rexval/50_samples_gt_and_candidates.csv')
    
    gt_dir = 'data/processed/gt_reports'
    os.makedirs(gt_dir, exist_ok=True)
    for i, row in rexval_reports.iterrows():
        with open(os.path.join(gt_dir, f'{i}.txt'), 'w') as f:
            f.write(row['gt_report'])
    
    candidate_dir = 'data/processed/candidate_reports'
    os.makedirs(candidate_dir, exist_ok=True)
    for i, row in rexval_reports.iterrows():
        for report in REPORT_TYPES:
            with open(os.path.join(candidate_dir, f'{i}_{report}.txt'), 'w') as f:
                f.write(row[report])
    
    gt_entities_dir = 'data/processed/gt_reports_entities'
    candidate_entities_dir = 'data/processed/candidate_reports_entities'
    pair_list = []
    for i, row in rexval_reports.iterrows():
        for report in REPORT_TYPES:
            pair_list.append({
                'gt_report': os.path.join(gt_dir, f'{i}.txt'),
                'gt_entities': os.path.join(gt_entities_dir, f'{i}.txt'),
                'candidate_report': os.path.join(candidate_dir, f'{i}_{report}.txt'),
                'candidate_entities': os.path.join(candidate_entities_dir, f'{i}_{report}.txt')
            })
    os.makedirs('data/metadata', exist_ok=True)
    with open('data/metadata/pair_list.json', 'w') as f:
        json.dump(pair_list, f, indent=2)
    print("Preprocessing complete!")

if __name__ == '__main__':
    run_preprocessing_rexval()
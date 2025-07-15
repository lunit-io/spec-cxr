#!/bin/bash
# List of configuration words and models
CONFIGS=(custom-v2) # chexpert padchest custom-v2
MODELS=(gpt-4o) # gpt-4o o3-mini claude-3-5-haiku-20241022 claude-3-5-sonnet-20241022

for config in "${CONFIGS[@]}"; do
    # Set CATEGORIES_DIR for this configuration
    export CATEGORIES_DIR="configs/categories/$config"
    
    # Define directories and prompt filenames based on the configuration word
    GT_TARGET_DIR="data/processed/gt_reports"
    GT_SAVING_DIR="data/processed/gt_reports_entities"
    CANDIDATE_TARGET_DIR="data/processed/candidate_reports"
    CANDIDATE_SAVING_DIR="data/processed/candidate_reports_entities"
    EVAL_SAVING_DIR="data/outputs/eval_results_2steps_v2"
    
    EXTRACT_PROMPT="extract_entities.txt"
    EVAL_PROMPT="evaluate_report_v2.txt"
    
    for model in "${MODELS[@]}"; do
        for run in {1..3}; do
            # Create a unique suffix including config, model, run number and timestamp
            RUN_SUFFIX="${config}_${model}_run${run}_$(date +'%Y%m%d_%H%M%S')"
            echo "Running pipeline for config: $config | model: $model | run: $run"
    
            # Use the current model for extraction and evaluation
            EXTRACT_MODEL="$model"
            EVAL_MODEL="$model"
    
            # Run the 2-steps pipeline v2 and log outputs
            python3 scripts/run_pipeline_2steps_v2.py \
              --gt_target_dir "$GT_TARGET_DIR" \
              --gt_saving_dir "$GT_SAVING_DIR" \
              --candidate_target_dir "$CANDIDATE_TARGET_DIR" \
              --candidate_saving_dir "$CANDIDATE_SAVING_DIR" \
              --extract_prompt "$EXTRACT_PROMPT" \
              --extract_model "$EXTRACT_MODEL" \
              --eval_saving_dir "$EVAL_SAVING_DIR" \
              --eval_prompt "$EVAL_PROMPT" \
              --eval_model "$EVAL_MODEL" \
              --run_suffix "$RUN_SUFFIX" >> logs/${RUN_SUFFIX}.log 2>&1
        done
    done
done

wait
echo "All experiments completed."

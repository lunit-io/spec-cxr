#!/bin/bash
# List of configuration words and models
CONFIGS=(custom-v2) # chexpert padchest custom-v2 
MODELS=(gpt-4o) # gpt-4o o3-mini o3-mini-high claude-3-5-haiku-20241022 claude-3-5-sonnet-20241022 claude-3-7-sonnet-20250219

for config in "${CONFIGS[@]}"; do
    # Set CATEGORIES_DIR for this configuration
    export CATEGORIES_DIR="configs/categories/$config"
    
    # Define directories and prompt filenames
    EVAL_SAVING_DIR="data/outputs/eval_results_oneshot"
    EXTRACT_EVAL_PROMPT="extract_and_evaluate.txt"
    
    for model in "${MODELS[@]}"; do
        for run in {1..2}; do
            # Create a unique suffix including config, model, iteration and timestamp
            RUN_SUFFIX="${config}_${model}_run${run}_$(date +'%Y%m%d_%H%M%S')"
            echo "Running pipeline for config: $config | model: $model | run: $run"
    
            # Run the all-at-once pipeline
            python3 scripts/run_pipeline_all_at_once.py \
              --eval_saving_dir "$EVAL_SAVING_DIR" \
              --extract_eval_prompt "$EXTRACT_EVAL_PROMPT" \
              --extract_eval_model "$model" \
              --run_suffix "$RUN_SUFFIX" >> logs/${RUN_SUFFIX}.log 2>&1
        done
    done
done

wait
echo "All experiments completed."

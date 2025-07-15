# SPEC-CXR: Advancing Clinical Safety through Entity-Level Performance Evaluation of Chest X-ray Report Generation

This project provides a code for SPEC-CXR, a modular and scalable pipeline for evaluating chest X-ray reports using AI models based on a pre-defined finding set.

## Project Structure

- **configs/**: Finding/Differential diagnosis categories and prompt templates.
- **data/**:
  - **raw/**: Original source files from the ReXVal dataset.
  - **processed/**: Contains ground truth reports (`gt_reports`) and generated reports (`candidate_reports`) in an organized format. Entity extraction results are saved in `gt_reports_entities` and `candidate_reports_entities`.
  - **metadata/**: Contains `pair_list.json`, which maps report pairs for comparison.
- **scripts/**: Runner scripts for different stages of the pipeline.
- **src/**: Reusable source code modules.
- **outputs/**: Directory for saving experiment outputs
- **logs/**: Directory for saving experiment logs

## Setup

1. Build the docker image:
   ```bash
   docker build -t spec_cxr_environment .
   ```

2. Run the container:
   ```bash
   docker run -it -v $(pwd):/workspace/spec-cxr -p 8888:8888 --gpus all --ipc host --name spec_cxr spec_cxr_environment:latest
   ```

3. Set your API keys in the `.env` file.

You’re now ready to start!

## Run Experiments

1. One-step approach (Submitted method in the paper)
   ```bash
   bash scripts/run_experiments_all_at_once.sh
   ```

2. Two-step approach (Consistent ground truth for comparing multiple generated reports for one GT report)
   ```bash
   bash scripts/run_experiments_2steps_v2.sh
   ```

## Customizable Configurations
Various configurations can be selected through the bash scripts:
- **CONFIGS**: Specifies the entity sets to use. `custom-v2` is the default set and the one used in our submitted paper.
- **MODELS**: Specifies which models to use. Both OpenAI and Anthropic models are supported.

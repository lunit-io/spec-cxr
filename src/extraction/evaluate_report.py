# Report evaluation using OpenAI API
# src/extraction/evaluate_report.py
import os
import json
from multiprocessing import Pool, cpu_count
from functools import partial
from pydantic import BaseModel
from typing import Literal, List
from dotenv import load_dotenv
from src.utils.api_client import get_api_client
from src.utils.import_category import finding_category_list, ddx_category_list

load_dotenv()

class_code = f'''
class EntityDetails(BaseModel):
    entity: Literal{finding_category_list()+ddx_category_list()}
    presence: Literal["TP", "FP", "TN", "FN"]
    location: Literal["aligned", "not-aligned", "not-available"]
    severity: Literal["aligned", "not-aligned", "not-available"]
    comparison: Literal["adding-unmentioned-comparison", "missing-mentioned-comparison", "other"]
'''
exec(class_code, globals())  # Execute the class definition in the global scope

class ReportEval(BaseModel):
    entities: list[EntityDetails]

def make_evaluate_report_prompt(prompt_filename, inputs):
    # Assume prompt templates are now under configs/prompts
    prompt_path = os.path.join('configs', 'prompts', prompt_filename)
    gt_report_path = inputs.get('gt_report')
    gt_entity_path = inputs.get('gt_entities')
    candidate_report_path = inputs.get('candidate_report')
    candidate_entity_path = inputs.get('candidate_entities')
    
    with open(prompt_path, 'r') as file:
        prompt_template = file.read()
    with open(gt_report_path, 'r') as file:
        gt_report = file.read()
    with open(gt_entity_path, 'r') as file:
        gt_entities = file.read()
    with open(candidate_report_path, 'r') as file:
        candidate_report = file.read()
    with open(candidate_entity_path, 'r') as file:
        candidate_entities = file.read()

    values = {
        'gt_report': gt_report,
        'gt_entities': gt_entities,
        'candidate_report': candidate_report,
        'candidate_entities': candidate_entities
    }
    return prompt_template.format(**values)

def process_single_file(inputs, prompt_filename, model_to_use):
    saving_path = inputs.get('saving_path')
    last_error = ""
    for attempt in range(3):
        try:
            client = get_api_client(model_to_use)
            prompt = make_evaluate_report_prompt(prompt_filename, inputs)
            messages = [{"role": "user", "content": prompt}]
            assistant_reply = client.generate_structured_response(
                messages=messages,
                response_format=ReportEval,
                model=model_to_use
            )
            with open(saving_path, 'w') as result_file:
                result_file.write(json.dumps(json.loads(assistant_reply), indent=4))
            return {'filename': saving_path, 'status': 'success', 'response': json.loads(assistant_reply)}
        except Exception as e:
            last_error = str(e)
            print(f"Attempt {attempt+1} failed for {saving_path}: {last_error}")
    return {'filename': saving_path, 'status': 'error', 'error': last_error}

def run_evaluation_pipeline(pair_list_path, saving_dir, prompt_filename, model_to_use):
    with open(pair_list_path, 'r') as f:
        inputs_list = json.load(f)
    for inputs in inputs_list:
        inputs['saving_path'] = os.path.join(saving_dir, os.path.basename(inputs['candidate_report']))
    os.makedirs(saving_dir, exist_ok=True)
    num_processes = min(cpu_count(), len(inputs_list))
    process_file = partial(process_single_file, prompt_filename=prompt_filename, model_to_use=model_to_use)
    with Pool(num_processes) as pool:
        results = pool.map(process_file, inputs_list)
    for result in results:
        status = "✓" if result['status'] == 'success' else "✗"
        print(f"{status} {result['filename']}")
        if result['status'] == 'error':
            print(f"   Error: {result['error']}")
# Extract entities from reports
import os
import json
from multiprocessing import Pool, cpu_count
from functools import partial
from pydantic import BaseModel
from typing import Literal, List
from dotenv import load_dotenv
from src.utils.api_client import get_api_client
from src.utils.import_category import finding_category_text, ddx_category_text, finding_category_list, ddx_category_list

load_dotenv()

class_code = f'''
class ExtractedEntities(BaseModel):
    findings: List[Literal{finding_category_list()}]
    ddx: List[Literal{ddx_category_list()}]
'''
exec(class_code, globals())  # Execute the class definition in the global scope

def make_extract_entities_prompt(prompt_filename, report_path):
    prompt_path = os.path.join('configs', 'prompts', prompt_filename)
    with open(prompt_path, 'r') as file:
        prompt_template = file.read()
    with open(report_path, 'r') as file:
        report = file.read()
    finding_category = finding_category_text()
    ddx_category = ddx_category_text()
    values = {
        'report': report,
        'finding_category': finding_category,
        'ddx_category': ddx_category
    }
    return prompt_template.format(**values)

def process_single_file(report_path, saving_path, prompt_filename, model_to_use):
    last_error = ""
    for attempt in range(3):
        try:
            client = get_api_client(model_to_use)
            prompt = make_extract_entities_prompt(prompt_filename, report_path)
            messages = [{"role": "user", "content": prompt}]
            assistant_reply = client.generate_structured_response(
                messages=messages,
                response_format=ExtractedEntities,
                model=model_to_use
            )
            with open(saving_path, 'w') as result_file:
                result_file.write(json.dumps(json.loads(assistant_reply), indent=4))
            return {'filename': report_path, 'status': 'success', 'response': json.loads(assistant_reply)}
        except Exception as e:
            last_error = str(e)
            print(f"Attempt {attempt+1} failed for {report_path}: {last_error}")
    return {'filename': report_path, 'status': 'error', 'error': last_error}

def run_extract_entities(target_dir, saving_dir, prompt_filename, model_to_use):
    report_files = os.listdir(target_dir)
    report_paths = [os.path.join(target_dir, rf) for rf in report_files]
    saving_paths = [os.path.join(saving_dir, rf) for rf in report_files]
    os.makedirs(saving_dir, exist_ok=True)
    num_processes = min(cpu_count(), len(report_paths))
    process_file = partial(process_single_file, prompt_filename=prompt_filename, model_to_use=model_to_use)
    input_files = list(zip(report_paths, saving_paths))
    with Pool(num_processes) as pool:
        results = pool.starmap(process_file, input_files)
    for result in results:
        status = "✓" if result['status'] == 'success' else "✗"
        print(f"{status} {result['filename']}")
        if result['status'] == 'error':
            print(f"   Error: {result['error']}")
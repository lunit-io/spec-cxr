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
    entities: List[EntityDetails]

import json

def generate_report_eval_schema(entity_values):
    """
    Generate a JSON schema for ReportEval ensuring that every allowed entity value is present at least once.
    
    Parameters:
        entity_values (list): A list of allowed string values for the "entity" field.
        
    Returns:
        dict: A JSON schema as a dictionary.
    """
    inner_schema = {
        "type": "object",
        "properties": {
            "presence": {
                "type": "string",
                "enum": ["TP", "FP", "TN", "FN"]
            },
            "location": {
                "type": "string",
                "enum": ["aligned", "not-aligned", "not-available"]
            },
            "severity": {
                "type": "string",
                "enum": ["aligned", "not-aligned", "not-available"]
            },
            "comparison": {
                "type": "string",
                "enum": ["adding-unmentioned-comparison", "missing-mentioned-comparison", "other"]
            }
        },
        "required": ["presence", "location", "severity", "comparison"],
        "additionalProperties": False
    }

    # Build the top-level schema using dictionary comprehension
    schema = {
        "type": "object",
        "properties": {
        entity: inner_schema for entity in entity_values
        },
        "required": entity_values,
        "additionalProperties": False
    }
    return { "type": "json_schema", "json_schema": {"name": "report_eval_response", "schema": schema, "strict": True }}

def dict_to_list_format(entity_dict):
    """
    Converts a dictionary with entity names as keys into a list of dictionaries.
    
    Args:
        entity_dict (dict): Dictionary where each key is an entity name and each value is
                            a dictionary with properties "presence", "location", "severity", and "comparison".
                            
    Returns:
        list: A list of dictionaries where each dictionary includes the entity name under the key "entity"
              along with its corresponding properties.
    """
    return {"entities": [{"entity": key, **props} for key, props in entity_dict.items()]}

# Renamed and updated function to evaluate full entity attributes
def evaluate_entity_attributes(gt_entity_path: str, candidate_entity_path: str) -> list:
    # Read ground truth entities
    with open(gt_entity_path, 'r') as f:
        gt_data = json.load(f)
    # Read candidate entities
    with open(candidate_entity_path, 'r') as f:
        candidate_data = json.load(f)
    # Extract lists from both files
    gt_entities = set(gt_data.get("findings", []) + gt_data.get("ddx", []))
    candidate_entities = set(candidate_data.get("findings", []) + candidate_data.get("ddx", []))
    all_entities = gt_entities.union(candidate_entities)
    evaluation = []
    for entity in all_entities:
        if entity in gt_entities and entity in candidate_entities:
            presence = "TP"
            location = ""
            severity = ""
            comparison = ""
        elif entity in candidate_entities and entity not in gt_entities:
            presence = "FP"
            location = "not-available"
            severity = "not-available"
            comparison = "other"
        elif entity in gt_entities and entity not in candidate_entities:
            presence = "FN"
            location = "not-available"
            severity = "not-available"
            comparison = "other"
        evaluation.append({
            "entity": entity,
            "presence": presence,
            "location": location,
            "severity": severity,
            "comparison": comparison
        })
    return evaluation

def get_output_example(response_format_type: str) -> str:
    if response_format_type == "pydantic":
        return """```
[  
    {
        "entity": "entity_name1",
        "presence": "TP/FP/TN/FN",
        "location": "aligned/not-aligned/not-available",
        "severity": "aligned/not-aligned/not-available",
        "comparison": "adding-unmentioned-comparison/missing-mentioned-comparison/other"
    },
    {
        "entity": "entity_name2",
        "presence": "TP/FP/TN/FN",
        "location": "aligned/not-aligned/not-available",
        "severity": "aligned/not-aligned/not-available",
        "comparison": "adding-unmentioned-comparison/missing-mentioned-comparison/other"
    },
    ...
]
```"""
    elif response_format_type == "json":
        return """```
{
    "entity_name1" : {
        "presence": "TP/FP/TN/FN",
        "location": "aligned/not-aligned/not-available",
        "severity": "aligned/not-aligned/not-available",
        "comparison": "adding-unmentioned-comparison/missing-mentioned-comparison/other"
    },
    "entity_name2": {
        "presence": "TP/FP/TN/FN",
        "location": "aligned/not-aligned/not-available",
        "severity": "aligned/not-aligned/not-available",
        "comparison": "adding-unmentioned-comparison/missing-mentioned-comparison/other"
    },
    ...
}
```"""
    else:
        raise ValueError(f"Unsupported response format type: {response_format_type}")

# Function to create the evaluation prompt
def make_evaluate_report_prompt(prompt_filename: str, inputs: dict, response_format_type: str) -> str:
    # Build prompt path
    prompt_path = os.path.join('configs', 'prompts', prompt_filename)
    gt_report_path = inputs.get('gt_report')
    candidate_report_path = inputs.get('candidate_report')
    gt_entity_path = inputs.get('gt_entities')
    candidate_entity_path = inputs.get('candidate_entities')
    
    # Read prompt template and reports
    with open(prompt_path, 'r') as file:
        prompt_template = file.read()
    with open(gt_report_path, 'r') as file:
        gt_report = file.read()
    with open(candidate_report_path, 'r') as file:
        candidate_report = file.read()
        
    # Use the updated function to get entity evaluations
    entity_evaluation = evaluate_entity_attributes(gt_entity_path, candidate_entity_path)
    output_example = get_output_example(response_format_type)
    
    # Format the prompt with all required values
    values = {
        'gt_report': gt_report,
        'candidate_report': candidate_report,
        'pre_output': str(entity_evaluation),
        'output_example': output_example
    }
    return prompt_template.format(**values)

# Updated function to validate the assistant response against expected evaluation results based on the new list format
def validate_entity_evaluation(assistant_resp: dict, expected_evaluation: list):
    assistant_mapping = {item["entity"]: item["presence"] for item in assistant_resp.get("entities", [])}
    expected_mapping = {item["entity"]: item["presence"] for item in expected_evaluation}
    for entity, expected_presence in expected_mapping.items():
        if entity not in assistant_mapping:
            raise ValueError(f"Entity '{entity}' missing in assistant response.")
        if expected_presence in ("TP", "FP") and assistant_mapping[entity] != expected_presence:
            raise ValueError(f"Entity '{entity}' presence mismatch: expected '{expected_presence}', got '{assistant_mapping[entity]}'.")
    return True

# New function to reconcile raw response with expected evaluation
def reconcile_entity_evaluation(raw_resp: dict, expected_evaluation: list) -> dict:
    # Build mappings for quick lookup
    expected_mapping = {item["entity"]: item for item in expected_evaluation}
    raw_entities = {item["entity"]: item for item in raw_resp.get("entities", [])}
    # Update raw response with expected values for discrepancies
    for entity, expected_item in expected_mapping.items():
        if entity not in raw_entities:
            raw_resp["entities"].append(expected_item)
        else:
            raw_item = raw_entities[entity]
            if raw_item["presence"] != expected_item["presence"]:
                raw_item["presence"] = expected_item["presence"]
            if expected_item["location"] != "" and raw_item["location"] != expected_item["location"]:
                raw_item["location"] = expected_item["location"]
            if expected_item["severity"] != "" and raw_item["severity"] != expected_item["severity"]:
                raw_item["severity"] = expected_item["severity"]
            # Optionally update other attributes if required
            if not raw_item["location"]:
                raw_item["location"] = "not-available"
            if not raw_item["severity"]:
                raw_item["severity"] = "not-available"
            if not raw_item["comparison"]:
                raw_item["comparison"] = "other"
    for entity, raw_item in raw_entities.items():
        if entity not in expected_mapping:
            raw_resp["entities"].remove(raw_item)
    return raw_resp

# Updated process_single_file to call the renamed function
def process_single_file(inputs, prompt_filename, model_to_use):
    saving_path = inputs.get('saving_path')
    last_error = ""
    gt_entity_path = inputs.get('gt_entities')
    candidate_entity_path = inputs.get('candidate_entities')
    expected_evaluation = evaluate_entity_attributes(gt_entity_path, candidate_entity_path)
    entities = [item["entity"] for item in expected_evaluation]
    eval_schema = generate_report_eval_schema(entities)

    if len(expected_evaluation) == 0:
        with open(saving_path, 'w') as result_file:
            result_file.write(json.dumps({'entities': []}, indent=4))
        return {'filename': saving_path, 'status': 'success', 'response': {'entities': []}}

    for attempt in range(3):
        try:
            client = get_api_client(model_to_use)
            try:
                prompt = make_evaluate_report_prompt(prompt_filename, inputs, response_format_type="json")
                messages = [{"role": "user", "content": prompt}]
                assistant_reply = client.generate_structured_response(
                    messages=messages,
                    response_format=eval_schema,
                    model=model_to_use
                )
                raw_response = json.loads(assistant_reply)
                raw_response = dict_to_list_format(raw_response) # format the response to the expected format {entities: [{entity: ..., presence: ..., location: ..., severity: ..., comparison: ...}]}
            except Exception as e:
                if "Invalid schema for response_format" in str(e):
                    prompt = make_evaluate_report_prompt(prompt_filename, inputs, response_format_type="pydantic")
                    messages = [{"role": "user", "content": prompt}]
                    assistant_reply = client.generate_structured_response(
                        messages=messages,
                        response_format=ReportEval,
                        model=model_to_use
                    )
                    raw_response = json.loads(assistant_reply)
                else:
                    raise e
            # Reconcile and validate the response
            raw_response = reconcile_entity_evaluation(raw_response, expected_evaluation)
            validate_entity_evaluation(raw_response, expected_evaluation)
            with open(saving_path, 'w') as result_file:
                result_file.write(json.dumps(raw_response, indent=4))
            return {'filename': saving_path, 'status': 'success', 'response': raw_response}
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
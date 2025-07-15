# ReportEvaluator and evaluation routines
import os
import json
from multiprocessing import Pool, cpu_count
from functools import partial
from pydantic import BaseModel
from typing import Literal
from src.utils.api_client import get_api_client
from src.extraction.evaluate_report import make_evaluate_report_prompt

# Define the data models for parsing the OpenAI API responses.
class EntityDetails(BaseModel):
    entity: str
    presence: Literal["TP", "FP", "TN", "FN"]
    location: Literal["aligned", "not-aligned", "not-available"]
    severity: Literal["aligned", "not-aligned", "not-available"]
    comparison: Literal["including-wrong-comparison", "missed-previous-comparison", "other"]

class ReportEval(BaseModel):
    entities: list[EntityDetails]

class ReportEvaluator:
    def __init__(self, pair_list_path="data/metadata/pair_list.json", saving_dir="data/eval_results",
                 prompt_filename="evaluate_report.txt", model="o1"):
        """
        Initializes the evaluator with paths for the pair list metadata, the directory to save evaluation results,
        the prompt template filename, and the model to use.
        """
        self.pair_list_path = pair_list_path
        self.saving_dir = saving_dir
        self.prompt_filename = prompt_filename
        self.model = model

        if not os.path.exists(self.saving_dir):
            os.makedirs(self.saving_dir, exist_ok=True)

    def run_evaluation(self):
        """
        Loads the pair list, processes each file in parallel using the evaluation prompt,
        and prints a summary of results.
        """
        with open(self.pair_list_path, "r", encoding="utf-8") as f:
            inputs_list = json.load(f)

        # Set saving_path for each candidate report based on its filename.
        for inputs in inputs_list:
            inputs["saving_path"] = os.path.join(self.saving_dir, os.path.basename(inputs["candidate_report"]))

        num_processes = min(cpu_count(), len(inputs_list))
        process_file = partial(self.process_single_file,
                               prompt_filename=self.prompt_filename,
                               model_to_use=self.model)

        with Pool(num_processes) as pool:
            results = pool.map(process_file, inputs_list)

        # Print a summary of the evaluation results.
        for result in results:
            status = "✓" if result["status"] == "success" else "✗"
            print(f"{status} {result['filename']}")
            if result["status"] == "error":
                print(f"   Error: {result['error']}")

    def process_single_file(self, inputs, prompt_filename, model_to_use):
        """
        Processes a single evaluation by generating the prompt, calling the OpenAI API,
        and saving the evaluation result.
        """
        saving_path = inputs.get("saving_path")
        try:
            client = get_api_client(model_to_use)  # unified API client
            prompt = make_evaluate_report_prompt(prompt_filename, inputs)
            messages = [{"role": "user", "content": prompt}]
            assistant_reply = client.generate_structured_response(
                messages=messages,
                response_format=ReportEval,
                model=model_to_use
            )
            with open(saving_path, "w", encoding="utf-8") as result_file:
                result_file.write(assistant_reply.model_dump_json())
            return {"filename": saving_path, "status": "success", "response": assistant_reply}
        except Exception as e:
            return {"filename": saving_path, "status": "error", "error": str(e)}
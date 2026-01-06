from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import rootutils
from pydantic import BaseModel

root = rootutils.setup_root(__file__, indicator=".project_root", pythonpath=True)

from src.api_clients import get_api_client
from src.constants import (
    ALL_ENTITIES,
    ENTITY_EXTRACTION_PROMPT,
    EVALUATION_PROMPT,
    AttributeEvaluation,
    EntityExtraction,
    FindingPresence,
)


@dataclass
class EvaluationResult:
    """Container for evaluation results and metadata."""

    pred_report: str
    ref_report: str
    evaluation_result: List[Dict[str, Any]]
    error_counts: Optional[int] = None
    error_breakdown: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None


class ErrorCounter:
    """Handles counting of different types of evaluation errors."""

    def __init__(self):
        self.error_types = {
            "presence": {FindingPresence.FALSE_POSITIVE.value: 0, FindingPresence.FALSE_NEGATIVE.value: 0},
            "location": {AttributeEvaluation.NOT_ALIGNED.value.replace("-", "_"): 0},
            "severity": {AttributeEvaluation.NOT_ALIGNED.value.replace("-", "_"): 0},
            "comparison": {
                AttributeEvaluation.ADDING_UNMENTIONED_COMPARISON.value.replace("-", "_"): 0,
                AttributeEvaluation.MISSING_MENTIONED_COMPARISON.value.replace("-", "_"): 0,
            },
        }

    def count_errors(self, evaluation_result: List[Dict[str, Any]]) -> int:
        """Count total errors in evaluation result."""
        self._reset_counts()

        for finding_eval in evaluation_result:
            self._count_presence_errors(finding_eval)
            self._count_attribute_errors(finding_eval, "location")
            self._count_attribute_errors(finding_eval, "severity")
            self._count_comparison_errors(finding_eval)

        return self._get_total_errors()

    def _reset_counts(self) -> None:
        """Reset all error counts to zero."""
        for category in self.error_types.values():
            for error_type in category:
                category[error_type] = 0

    def _count_presence_errors(self, finding_eval: Dict[str, Any]) -> None:
        """Count presence-related errors."""
        presence = finding_eval.get("presence")
        if presence in self.error_types["presence"]:
            self.error_types["presence"][presence] += 1

    def _count_attribute_errors(self, finding_eval: Dict[str, Any], attribute: str) -> None:
        """Count errors for location and severity attributes."""
        if finding_eval.get(attribute) == AttributeEvaluation.NOT_ALIGNED.value:
            error_key = AttributeEvaluation.NOT_ALIGNED.value.replace("-", "_")
            self.error_types[attribute][error_key] += 1

    def _count_comparison_errors(self, finding_eval: Dict[str, Any]) -> None:
        """Count comparison-related errors."""
        comparison = finding_eval.get("comparison")
        if comparison in [
            AttributeEvaluation.ADDING_UNMENTIONED_COMPARISON.value,
            AttributeEvaluation.MISSING_MENTIONED_COMPARISON.value,
        ]:
            error_key = comparison.replace("-", "_")
            self.error_types["comparison"][error_key] += 1

    def _get_total_errors(self) -> int:
        """Calculate total number of errors across all categories."""
        return sum(sum(counts.values()) for counts in self.error_types.values())

    def get_error_breakdown(self) -> Dict[str, Any]:
        """Get detailed breakdown of error counts by category.

        Returns:
            Dictionary containing error counts by category and type
        """
        import copy

        return {"total_errors": self._get_total_errors(), "error_breakdown": copy.deepcopy(self.error_types)}


class EvaluationProcessor:
    """Handles the processing and validation of evaluation results."""

    def __init__(self):
        self.error_counter = ErrorCounter()

    def process_evaluation(self, pred: str, ref: str, evaluation_result: List[Dict[str, Any]]) -> EvaluationResult:
        """Process and validate evaluation results."""
        result = EvaluationResult(pred_report=pred, ref_report=ref, evaluation_result=evaluation_result)

        try:
            # Remove true negatives and count errors
            filtered_result = self._remove_true_negatives(evaluation_result)
            result.evaluation_result = filtered_result
            result.error_counts = self.error_counter.count_errors(filtered_result)
            result.error_breakdown = self.error_counter.get_error_breakdown()

        except Exception as e:
            result.error_message = str(e)

        return result

    def _remove_true_negatives(self, evaluation_result: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove true negative findings from evaluation result."""
        return [item for item in evaluation_result if item["presence"] != FindingPresence.TRUE_NEGATIVE.value]


class SPECCXRMetric:
    """Main metric class for SPEC-CXR evaluation."""

    def __init__(
        self,
        model_name: str = "gpt-4o",
        use_dynamic_schema: bool = True,
    ):
        """Initialize the SPEC-CXR metric evaluator.

        Args:
            model_name: The name of the model to use for evaluation
            use_dynamic_schema: Whether to use dynamic schema (currently unused)
        """
        self.use_dynamic_schema = use_dynamic_schema
        self.client = get_api_client(model_name)
        self.model_name = model_name
        self.evaluation_processor = EvaluationProcessor()

    def _extract_entities_from_single_report(self, report: str) -> List[Dict[str, Any]]:
        """Extract entities from a single report using the LLM."""
        values = {"entity_categories": ALL_ENTITIES, "report": report}
        entity_extraction_prompt = ENTITY_EXTRACTION_PROMPT.format(**values)
        response = self.client.generate_structured_response(
            messages=[{"role": "user", "content": entity_extraction_prompt}],
            response_format=EntityExtraction,
            model=self.model_name,
        )
        return response["entities"]

    def _extract_entities(self, pred: str, ref: str) -> Tuple[List[str], List[str]]:
        """Extract entities from predicted and reference reports using the LLM."""
        try:
            pred_entities = self._extract_entities_from_single_report(pred)
            ref_entities = self._extract_entities_from_single_report(ref)
            return [e["entity"] for e in pred_entities], [e["entity"] for e in ref_entities]
        except Exception as e:
            raise RuntimeError(f"Failed to extract entities: {str(e)}")

    def _create_output_example(self, pred_entities: List[str], ref_entities: List[str]) -> List[Dict[str, Any]]:
        """Create a template for the evaluation."""
        output_example = []
        all_extracted_entities = list(set(pred_entities + ref_entities))

        for entity in all_extracted_entities:
            in_pred = entity in pred_entities
            in_ref = entity in ref_entities

            if in_pred and in_ref:
                presence = "TP"  # True Positive
            elif not in_pred and in_ref:
                presence = "FN"  # False Negative
            elif in_pred and not in_ref:
                presence = "FP"  # False Positive
            else:  # not in_pred and not in_ref
                presence = "TN"  # True Negative

            output_example.append(
                {
                    "entity": entity,
                    "presence": presence,
                    "location": None,
                    "severity": None,
                    "comparison": None,
                }
            )
        return output_example

    def _evaluate_report(
        self, pred: str, ref: str, all_extracted_entities: List[str], output_example: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Evaluate a predicted report against a reference report using the LLM.

        Args:
            pred: The predicted report text
            ref: The reference report text

        Returns:
            List of evaluation results for each entity
        """
        values = {
            "ref_report": ref,
            "pred_report": pred,
            "output_example": output_example,
        }
        evaluation_prompt = EVALUATION_PROMPT.format(**values)

        class EntityStructure(BaseModel):
            entity: Literal[tuple(all_extracted_entities)]
            presence: Literal["TP", "FP", "TN", "FN"]
            location: Literal["aligned", "not-aligned", "not-available"]
            severity: Literal["aligned", "not-aligned", "not-available"]
            comparison: Literal["adding-unmentioned-comparison", "missing-mentioned-comparison", "other"]

        class ReportEval(BaseModel):
            entities: List[EntityStructure]  # noqa: F821

        response = self.client.generate_structured_response(
            messages=[{"role": "user", "content": evaluation_prompt}], response_format=ReportEval, model=self.model_name
        )
        return response["entities"]

    def evaluate(self, pred: str, ref: str) -> Dict[str, Any]:
        """Evaluate a predicted report against a reference report.

        Args:
            pred: The predicted report text
            ref: The reference report text

        Returns:
            Dictionary containing evaluation results and metadata
        """
        pred_entities, ref_entities = self._extract_entities(pred, ref)
        output_example = self._create_output_example(pred_entities, ref_entities)
        all_extracted_entities = list(set(pred_entities + ref_entities))
        evaluation_result = self._evaluate_report(pred, ref, all_extracted_entities, output_example)
        processed_result = self.evaluation_processor.process_evaluation(pred, ref, evaluation_result)

        return {
            "pred_report": processed_result.pred_report,
            "ref_report": processed_result.ref_report,
            "evaluation_result": processed_result.evaluation_result,
            "error_counts": processed_result.error_counts,
            "error_breakdown": processed_result.error_breakdown,
            "error_message": processed_result.error_message,
        }

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import rootutils

root = rootutils.setup_root(__file__, indicator=".project_root", pythonpath=True)

from src.api_clients import get_api_client
from src.constants import (
    DDX_CATEGORIES,
    EVALUATION_PROMPT,
    FINDING_CATEGORIES,
    AttributeEvaluation,
    FindingPresence,
    ReportEval,
)


@dataclass
class EvaluationResult:
    """Container for evaluation results and metadata."""

    pred_report: str
    ref_report: str
    evaluation_result: List[Dict[str, Any]]
    error_counts: Optional[int] = None
    schema_validation_error: bool = False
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
            self._count_location_errors(finding_eval)
            self._count_severity_errors(finding_eval)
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

    def _count_location_errors(self, finding_eval: Dict[str, Any]) -> None:
        """Count location-related errors."""
        if finding_eval.get("location") == AttributeEvaluation.NOT_ALIGNED.value:
            self.error_types["location"][AttributeEvaluation.NOT_ALIGNED.value.replace("-", "_")] += 1

    def _count_severity_errors(self, finding_eval: Dict[str, Any]) -> None:
        """Count severity-related errors."""
        if finding_eval.get("severity") == AttributeEvaluation.NOT_ALIGNED.value:
            self.error_types["severity"][AttributeEvaluation.NOT_ALIGNED.value.replace("-", "_")] += 1

    def _count_comparison_errors(self, finding_eval: Dict[str, Any]) -> None:
        """Count comparison-related errors."""
        comparison = finding_eval.get("comparison")
        if comparison == AttributeEvaluation.ADDING_UNMENTIONED_COMPARISON.value:
            self.error_types["comparison"][
                AttributeEvaluation.ADDING_UNMENTIONED_COMPARISON.value.replace("-", "_")
            ] += 1
        elif comparison == AttributeEvaluation.MISSING_MENTIONED_COMPARISON.value:
            self.error_types["comparison"][
                AttributeEvaluation.MISSING_MENTIONED_COMPARISON.value.replace("-", "_")
            ] += 1

    def _get_total_errors(self) -> int:
        """Calculate total number of errors across all categories."""
        return sum(sum(counts.values()) for counts in self.error_types.values())


class EvaluationProcessor:
    """Handles the processing and validation of evaluation results."""

    def __init__(self):
        self.error_counter = ErrorCounter()

    def process_evaluation(self, pred: str, ref: str, evaluation_result: List[Dict[str, Any]]) -> EvaluationResult:
        """Process and validate evaluation results."""
        result = EvaluationResult(pred_report=pred, ref_report=ref, evaluation_result=evaluation_result)

        try:
            # Validate schema
            ReportEval.model_validate({"entities": evaluation_result})

            # Remove true negatives and count errors
            filtered_result = self._remove_true_negatives(evaluation_result)
            result.evaluation_result = filtered_result
            result.error_counts = self.error_counter.count_errors(filtered_result)

        except Exception as e:
            result.schema_validation_error = True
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

    def _evaluate_report(self, pred: str, ref: str) -> List[Dict[str, Any]]:
        """Evaluate a predicted report against a reference report using the LLM.

        Args:
            pred: The predicted report text
            ref: The reference report text

        Returns:
            List of evaluation results for each entity
        """
        values = {
            "finding_category": FINDING_CATEGORIES,
            "ddx_category": DDX_CATEGORIES,
            "ref_report": ref,
            "pred_report": pred,
        }
        evaluation_prompt = EVALUATION_PROMPT.format(**values)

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
        evaluation_result = self._evaluate_report(pred, ref)
        processed_result = self.evaluation_processor.process_evaluation(pred, ref, evaluation_result)

        return {
            "pred_report": processed_result.pred_report,
            "ref_report": processed_result.ref_report,
            "evaluation_result": processed_result.evaluation_result,
            "error_counts": processed_result.error_counts,
            "schema_validation_error": processed_result.schema_validation_error,
            "error_message": processed_result.error_message,
        }

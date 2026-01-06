"""Metrics calculation utilities for SPEC-CXR evaluation."""

from typing import Any, Dict, List
import numpy as np


class MetricsCalculator:
    """Handles calculation of precision, recall, F1 and related metrics."""
    
    @staticmethod
    def extract_binary_labels_from_evaluation(evaluation_result: List[Dict[str, Any]]) -> Dict[str, str]:
        """Extract binary labels from SPECCXRMetric evaluation result.
        
        Maps entity names to presence labels (TP, FP, TN, FN)
        
        Args:
            evaluation_result: List of evaluation results from SPECCXRMetric
            
        Returns:
            Dictionary mapping entity names to presence labels
        """
        binary_labels = {}
        for entity_eval in evaluation_result:
            entity_name = entity_eval["entity"]
            presence = entity_eval["presence"]
            binary_labels[entity_name] = presence
        return binary_labels
    
    @staticmethod
    def calculate_entity_metrics(labels: Dict[str, Dict[str, str]], entity: str) -> Dict[str, Any]:
        """Calculate precision, recall, and F1 score for a specific entity.
        
        The presence labels (TP/FP/FN/TN) already encode the relationship between
        predicted and reference reports, so we directly count them:
        - TP: entity present in both pred and ref
        - FP: entity present in pred only  
        - FN: entity present in ref only
        - TN: entity absent from both
        
        Args:
            labels: Dictionary mapping case_id to entity labels
            entity: Entity name to calculate metrics for
            
        Returns:
            Dictionary with precision, recall, f1, and confusion matrix counts
        """
        tp = fp = fn = tn = 0
        
        for case_id in labels:
            presence = labels[case_id].get(entity)
            if presence is None:
                continue
                
            if presence == "TP":
                tp += 1
            elif presence == "FP":
                fp += 1
            elif presence == "FN":
                fn += 1
            elif presence == "TN":
                tn += 1
        
        # Calculate metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            "precision": precision,
            "recall": recall, 
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn
        }
    
    @staticmethod
    def categorize_entities_by_positive_count(entity_metrics: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
        """Categorize entities based on their positive case counts.
        
        Args:
            entity_metrics: Dictionary mapping entity names to their metrics
            
        Returns:
            Dictionary with categorized entity lists
        """
        entities_with_any_positives = []  # At least 1 positive case
        entities_with_10plus_positives = []  # At least 10 positive cases  
        entities_without_positives = []  # No positive cases
        
        for entity, metrics in entity_metrics.items():
            positive_count = metrics["tp"] + metrics["fn"]
            
            if positive_count >= 10:
                entities_with_10plus_positives.append(entity)
                entities_with_any_positives.append(entity)
            elif positive_count > 0:
                entities_with_any_positives.append(entity)
            else:
                entities_without_positives.append(entity)
        
        return {
            "entities_with_any_positives": entities_with_any_positives,
            "entities_with_10plus_positives": entities_with_10plus_positives,
            "entities_without_positives": entities_without_positives
        }
    
    @staticmethod
    def calculate_macro_averages(entity_metrics: Dict[str, Dict[str, Any]], 
                               entity_categories: Dict[str, List[str]]) -> Dict[str, float]:
        """Calculate macro averages for different entity categories.
        
        Args:
            entity_metrics: Dictionary mapping entity names to their metrics
            entity_categories: Categorized entity lists
            
        Returns:
            Dictionary with macro average metrics
        """
        results = {}
        
        # Calculate macro averages for entities with any positive cases (>= 1)
        entities_any = entity_categories["entities_with_any_positives"]
        if entities_any:
            results["macro_precision_any"] = np.mean([entity_metrics[entity]["precision"] for entity in entities_any])
            results["macro_recall_any"] = np.mean([entity_metrics[entity]["recall"] for entity in entities_any])
            results["macro_f1_any"] = np.mean([entity_metrics[entity]["f1"] for entity in entities_any])
        else:
            results["macro_precision_any"] = 0.0
            results["macro_recall_any"] = 0.0
            results["macro_f1_any"] = 0.0
        
        # Calculate macro averages for entities with at least 10 positive cases
        entities_10plus = entity_categories["entities_with_10plus_positives"]
        if entities_10plus:
            results["macro_precision_10plus"] = np.mean([entity_metrics[entity]["precision"] for entity in entities_10plus])
            results["macro_recall_10plus"] = np.mean([entity_metrics[entity]["recall"] for entity in entities_10plus])
            results["macro_f1_10plus"] = np.mean([entity_metrics[entity]["f1"] for entity in entities_10plus])
        else:
            results["macro_precision_10plus"] = 0.0
            results["macro_recall_10plus"] = 0.0
            results["macro_f1_10plus"] = 0.0
        
        return results
    
    @staticmethod
    def calculate_all_entity_metrics(labels: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
        """Calculate metrics for all entities found in the labels.
        
        Args:
            labels: Dictionary mapping case_id to entity labels
            
        Returns:
            Complete metrics results including entity metrics and macro averages
        """
        # Find all unique entities
        all_entities = set()
        for case_labels in labels.values():
            all_entities.update(case_labels.keys())
        
        # Calculate metrics for each entity
        entity_metrics = {}
        for entity in all_entities:
            entity_metrics[entity] = MetricsCalculator.calculate_entity_metrics(labels, entity)
        
        # Categorize entities by positive count
        entity_categories = MetricsCalculator.categorize_entities_by_positive_count(entity_metrics)
        
        # Calculate macro averages
        macro_averages = MetricsCalculator.calculate_macro_averages(entity_metrics, entity_categories)
        
        # Combine all results
        results = {
            "entity_metrics": entity_metrics,
            **macro_averages,
            **entity_categories,
            "num_entities_any_positive": len(entity_categories["entities_with_any_positives"]),
            "num_entities_10plus_positive": len(entity_categories["entities_with_10plus_positives"]),
            "num_entities_excluded": len(entity_categories["entities_without_positives"])
        }
        
        return results

"""Data loading utilities for SPEC-CXR evaluation."""

import json
from typing import Dict, List, Tuple


class DataLoader:
    """Handles loading and validation of ground truth and prediction data."""
    
    @staticmethod
    def load_json_data(file_path: str) -> List[Dict]:
        """Load data from a JSON file.
        
        Args:
            file_path: Path to the JSON file
            
        Returns:
            List of dictionaries containing the data
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            json.JSONDecodeError: If the file contains invalid JSON
        """
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            return data
        except FileNotFoundError:
            raise FileNotFoundError(f"Data file not found: {file_path}")
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError(f"Invalid JSON in file {file_path}: {str(e)}")
    
    @staticmethod
    def load_evaluation_data(gt_file: str, pred_file: str) -> Tuple[List[Dict], List[Dict]]:
        """Load ground truth and prediction data from JSON files.
        
        Expected format: list of dicts with 'study_id' and 'report' fields
        
        Args:
            gt_file: Path to ground truth JSON file
            pred_file: Path to predictions JSON file
            
        Returns:
            Tuple of (ground_truth_data, prediction_data)
        """
        print(f"Loading ground truth data from {gt_file}")
        gt_data = DataLoader.load_json_data(gt_file)
        print(f"Loaded {len(gt_data)} ground truth records")
        
        print(f"Loading prediction data from {pred_file}")
        pred_data = DataLoader.load_json_data(pred_file)
        print(f"Loaded {len(pred_data)} prediction records\n")
        
        return gt_data, pred_data
    
    @staticmethod
    def validate_data_format(data: List[Dict], data_type: str = "data") -> None:
        """Validate that data has the expected format.
        
        Args:
            data: List of data records to validate
            data_type: Type of data for error messages
            
        Raises:
            ValueError: If data format is invalid
        """
        if not isinstance(data, list):
            raise ValueError(f"{data_type} must be a list")
        
        for i, record in enumerate(data):
            if not isinstance(record, dict):
                raise ValueError(f"{data_type} record {i} must be a dictionary")
            
            required_fields = ['study_id', 'report']
            for field in required_fields:
                if field not in record:
                    raise ValueError(f"{data_type} record {i} missing required field: {field}")
                
                if not isinstance(record[field], str):
                    raise ValueError(f"{data_type} record {i} field '{field}' must be a string")
    
    @staticmethod
    def check_data_consistency(gt_data: List[Dict], pred_data: List[Dict]) -> Dict[str, set]:
        """Check consistency between ground truth and prediction data.
        
        Args:
            gt_data: Ground truth data
            pred_data: Prediction data
            
        Returns:
            Dictionary with consistency information including missing IDs
        """
        gt_ids = {item["study_id"] for item in gt_data}
        pred_ids = {item["study_id"] for item in pred_data}
        
        missing_in_pred = gt_ids - pred_ids
        missing_in_gt = pred_ids - gt_ids
        common_ids = gt_ids & pred_ids
        
        if missing_in_pred:
            print(f"Warning: {len(missing_in_pred)} study_ids in ground truth are missing in predictions")
        
        if missing_in_gt:
            print(f"Warning: {len(missing_in_gt)} study_ids in predictions are missing in ground truth")
        
        return {
            'gt_ids': gt_ids,
            'pred_ids': pred_ids,
            'missing_in_pred': missing_in_pred,
            'missing_in_gt': missing_in_gt,
            'common_ids': common_ids
        }

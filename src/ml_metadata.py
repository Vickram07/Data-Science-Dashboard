"""ML Model Metadata System - Track training history and performance."""

import json
import time
from datetime import datetime
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np


class ModelMetadata:
    """Store and manage metadata for a trained model."""
    
    def __init__(
        self,
        model_name: str,
        task_type: str,
        model_key: str,
        version: str = "1.0"
    ):
        self.model_name = model_name
        self.task_type = task_type
        self.model_key = model_key
        self.version = version
        self.created_at = datetime.now().isoformat()
        
        # Training metadata
        self.training_time = None
        self.n_samples_train = None
        self.n_samples_test = None
        self.n_features = None
        self.feature_names = []
        self.target_name = None
        
        # Hyperparameters
        self.hyperparameters = {}
        
        # Performance metrics
        self.metrics = {}
        self.train_metrics = {}
        self.test_metrics = {}
        
        # Feature importance
        self.feature_importance = None
        
        # Predictions
        self.predictions = None
        self.prediction_time = None
        
        # Additional info
        self.notes = ""
        self.tags = []
    
    def set_training_info(
        self,
        n_samples_train: int,
        n_samples_test: int,
        n_features: int,
        feature_names: List[str],
        target_name: str
    ):
        """Set training dataset information."""
        self.n_samples_train = n_samples_train
        self.n_samples_test = n_samples_test
        self.n_features = n_features
        self.feature_names = feature_names
        self.target_name = target_name
    
    def set_hyperparameters(self, params: Dict):
        """Set model hyperparameters."""
        self.hyperparameters = params
    
    def set_metrics(self, metrics: Dict, split: str = 'test'):
        """Set performance metrics."""
        if split == 'train':
            self.train_metrics = metrics
        elif split == 'test':
            self.test_metrics = metrics
        else:
            self.metrics = metrics
    
    def set_feature_importance(self, importance: Dict):
        """Set feature importance scores."""
        self.feature_importance = importance
    
    def set_training_time(self, seconds: float):
        """Set training time in seconds."""
        self.training_time = seconds
    
    def set_predictions(self, predictions: np.ndarray, time_seconds: float = None):
        """Set model predictions."""
        self.predictions = predictions.tolist() if isinstance(predictions, np.ndarray) else predictions
        self.prediction_time = time_seconds
    
    def add_note(self, note: str):
        """Add a note to the metadata."""
        self.notes += f"\n{datetime.now().isoformat()}: {note}"
    
    def add_tag(self, tag: str):
        """Add a tag to the metadata."""
        if tag not in self.tags:
            self.tags.append(tag)
    
    def to_dict(self) -> Dict:
        """Convert metadata to dictionary."""
        return {
            'model_name': self.model_name,
            'task_type': self.task_type,
            'model_key': self.model_key,
            'version': self.version,
            'created_at': self.created_at,
            'training_time': self.training_time,
            'n_samples_train': self.n_samples_train,
            'n_samples_test': self.n_samples_test,
            'n_features': self.n_features,
            'feature_names': self.feature_names,
            'target_name': self.target_name,
            'hyperparameters': self.hyperparameters,
            'metrics': self.metrics,
            'train_metrics': self.train_metrics,
            'test_metrics': self.test_metrics,
            'feature_importance': self.feature_importance,
            'prediction_time': self.prediction_time,
            'notes': self.notes,
            'tags': self.tags
        }
    
    def to_json(self) -> str:
        """Convert metadata to JSON string."""
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'ModelMetadata':
        """Create ModelMetadata from dictionary."""
        metadata = cls(
            model_name=data['model_name'],
            task_type=data['task_type'],
            model_key=data['model_key'],
            version=data.get('version', '1.0')
        )
        
        # Restore all fields
        for key, value in data.items():
            if hasattr(metadata, key):
                setattr(metadata, key, value)
        
        return metadata
    
    @classmethod
    def from_json(cls, json_str: str) -> 'ModelMetadata':
        """Create ModelMetadata from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)


class ModelHistory:
    """Track history of multiple model training runs."""
    
    def __init__(self):
        self.history: List[ModelMetadata] = []
    
    def add_model(self, metadata: ModelMetadata):
        """Add a model to history."""
        self.history.append(metadata)
    
    def get_all_models(self) -> List[ModelMetadata]:
        """Get all models in history."""
        return self.history
    
    def get_models_by_task(self, task_type: str) -> List[ModelMetadata]:
        """Get models filtered by task type."""
        return [m for m in self.history if m.task_type == task_type]
    
    def get_models_by_key(self, model_key: str) -> List[ModelMetadata]:
        """Get models filtered by model key."""
        return [m for m in self.history if m.model_key == model_key]
    
    def get_best_model(self, metric: str = 'r2', task_type: Optional[str] = None) -> Optional[ModelMetadata]:
        """Get best performing model by metric."""
        models = self.history if task_type is None else self.get_models_by_task(task_type)
        
        if not models:
            return None
        
        # Filter models that have the metric
        models_with_metric = [m for m in models if metric in m.test_metrics or metric in m.metrics]
        
        if not models_with_metric:
            return None
        
        # Get metric value
        def get_metric_value(m):
            if metric in m.test_metrics:
                return m.test_metrics[metric]
            return m.metrics.get(metric, float('-inf'))
        
        # For error metrics (lower is better), negate the value
        error_metrics = ['rmse', 'mae', 'mse', 'mape']
        if metric.lower() in error_metrics:
            return min(models_with_metric, key=get_metric_value)
        else:
            return max(models_with_metric, key=get_metric_value)
    
    def get_comparison_table(self, task_type: Optional[str] = None) -> pd.DataFrame:
        """Get comparison table of all models."""
        models = self.history if task_type is None else self.get_models_by_task(task_type)
        
        if not models:
            return pd.DataFrame()
        
        data = []
        for m in models:
            row = {
                'Model': m.model_name,
                'Task': m.task_type,
                'Version': m.version,
                'Training Time (s)': m.training_time,
                'Samples (Train)': m.n_samples_train,
                'Samples (Test)': m.n_samples_test,
                'Features': m.n_features,
                'Created': m.created_at
            }
            
            # Add metrics
            all_metrics = {**m.metrics, **m.test_metrics}
            for metric_name, metric_value in all_metrics.items():
                row[metric_name.upper()] = metric_value
            
            data.append(row)
        
        return pd.DataFrame(data)
    
    def clear(self):
        """Clear all history."""
        self.history = []
    
    def to_json(self) -> str:
        """Export history to JSON."""
        return json.dumps([m.to_dict() for m in self.history], indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'ModelHistory':
        """Import history from JSON."""
        history = cls()
        data = json.loads(json_str)
        for model_data in data:
            history.add_model(ModelMetadata.from_dict(model_data))
        return history


def create_model_card(metadata: ModelMetadata) -> str:
    """
    Create a model card (documentation) for a trained model.
    
    Args:
        metadata: Model metadata
        
    Returns:
        Formatted model card as string
    """
    card = f"""
# Model Card: {metadata.model_name}

## Model Information
- **Task Type**: {metadata.task_type}
- **Model Key**: {metadata.model_key}
- **Version**: {metadata.version}
- **Created**: {metadata.created_at}

## Training Information
- **Training Samples**: {metadata.n_samples_train}
- **Test Samples**: {metadata.n_samples_test}
- **Number of Features**: {metadata.n_features}
- **Target Variable**: {metadata.target_name}
- **Training Time**: {metadata.training_time:.2f} seconds

## Features
{', '.join(metadata.feature_names)}

## Hyperparameters
"""
    
    for param, value in metadata.hyperparameters.items():
        card += f"- **{param}**: {value}\n"
    
    card += "\n## Performance Metrics\n"
    
    if metadata.test_metrics:
        card += "\n### Test Set\n"
        for metric, value in metadata.test_metrics.items():
            card += f"- **{metric.upper()}**: {value:.4f}\n"
    
    if metadata.train_metrics:
        card += "\n### Training Set\n"
        for metric, value in metadata.train_metrics.items():
            card += f"- **{metric.upper()}**: {value:.4f}\n"
    
    if metadata.feature_importance:
        card += "\n## Feature Importance\n"
        # Sort by importance
        sorted_features = sorted(
            metadata.feature_importance.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )
        for feature, importance in sorted_features[:10]:  # Top 10
            card += f"- **{feature}**: {importance:.4f}\n"
    
    if metadata.notes:
        card += f"\n## Notes\n{metadata.notes}\n"
    
    if metadata.tags:
        card += f"\n## Tags\n{', '.join(metadata.tags)}\n"
    
    return card

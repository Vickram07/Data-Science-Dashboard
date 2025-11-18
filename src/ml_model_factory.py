"""ML Model Factory - Instantiate and manage models."""

from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
from src.ml_models_registry import MODEL_REGISTRY, get_model_info, get_models_by_task


def get_model_instance(task_type: str, model_key: str, params: Optional[Dict] = None):
    """
    Get an instance of a model with specified parameters.
    
    Args:
        task_type: Type of task ('regression', 'classification', etc.)
        model_key: Model identifier key
        params: Optional parameters to override defaults
        
    Returns:
        Model instance
    """
    model_info = get_model_info(task_type, model_key)
    
    if model_info is None:
        raise ValueError(f"Model '{model_key}' not found for task '{task_type}'")
    
    model_class = model_info['model_class']
    default_params = model_info['default_params'].copy()
    
    # Override with custom params
    if params:
        default_params.update(params)
    
    return model_class(**default_params)


def get_all_models_for_task(task_type: str, params_override: Optional[Dict] = None):
    """
    Get instances of all models for a task type.
    
    Args:
        task_type: Type of task
        params_override: Optional dict of {model_key: params} to override defaults
        
    Returns:
        Dict of {model_key: model_instance}
    """
    models = get_models_by_task(task_type)
    instances = {}
    
    for model_key, model_info in models.items():
        params = None
        if params_override and model_key in params_override:
            params = params_override[model_key]
        
        instances[model_key] = get_model_instance(task_type, model_key, params)
    
    return instances


def recommend_models(
    task_type: str,
    n_samples: int,
    n_features: int,
    has_missing: bool = False,
    has_categorical: bool = False,
    priority: str = 'balanced'
) -> List[str]:
    """
    Recommend suitable models based on data characteristics.
    
    Args:
        task_type: Type of task
        n_samples: Number of samples
        n_features: Number of features
        has_missing: Whether data has missing values
        has_categorical: Whether data has categorical features
        priority: 'speed', 'accuracy', or 'balanced'
        
    Returns:
        List of recommended model keys
    """
    models = get_models_by_task(task_type)
    recommendations = []
    
    for model_key, model_info in models.items():
        # Check minimum samples
        if n_samples < model_info['min_samples']:
            continue
        
        # Check missing value handling
        if has_missing and not model_info['handles_missing']:
            continue
        
        # Check categorical handling
        if has_categorical and not model_info['handles_categorical']:
            continue
        
        # Priority-based filtering
        if priority == 'speed':
            if model_info['training_time'] in ['very_fast', 'fast']:
                recommendations.append(model_key)
        elif priority == 'accuracy':
            if model_info['complexity'] in ['medium', 'high']:
                recommendations.append(model_key)
        else:  # balanced
            recommendations.append(model_key)
    
    return recommendations


def validate_model_for_data(
    task_type: str,
    model_key: str,
    n_samples: int,
    has_missing: bool = False,
    has_categorical: bool = False
) -> Tuple[bool, str]:
    """
    Validate if a model is suitable for the data.
    
    Args:
        task_type: Type of task
        model_key: Model identifier
        n_samples: Number of samples
        has_missing: Whether data has missing values
        has_categorical: Whether data has categorical features
        
    Returns:
        Tuple of (is_valid, message)
    """
    model_info = get_model_info(task_type, model_key)
    
    if model_info is None:
        return False, f"Model '{model_key}' not found"
    
    # Check minimum samples
    if n_samples < model_info['min_samples']:
        return False, f"Insufficient samples. Need at least {model_info['min_samples']}, have {n_samples}"
    
    # Check missing values
    if has_missing and not model_info['handles_missing']:
        return False, "Model cannot handle missing values. Please impute or remove missing data."
    
    # Check categorical features
    if has_categorical and not model_info['handles_categorical']:
        return False, "Model cannot handle categorical features. Please encode them first."
    
    return True, "Model is suitable for this data"


def get_model_comparison_info(task_type: str) -> pd.DataFrame:
    """
    Get comparison table of all models for a task.
    
    Args:
        task_type: Type of task
        
    Returns:
        DataFrame with model comparison
    """
    models = get_models_by_task(task_type)
    
    comparison_data = []
    for model_key, model_info in models.items():
        comparison_data.append({
            'Model': model_info['name'],
            'Category': model_info['category'],
            'Complexity': model_info['complexity'],
            'Training Speed': model_info['training_time'],
            'Prediction Speed': model_info['prediction_time'],
            'Interpretability': model_info['interpretability'],
            'Handles Missing': '✓' if model_info['handles_missing'] else '✗',
            'Handles Categorical': '✓' if model_info['handles_categorical'] else '✗',
            'Min Samples': model_info['min_samples']
        })
    
    return pd.DataFrame(comparison_data)

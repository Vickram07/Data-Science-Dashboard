"""Tests for ML model registry and factory."""

import pytest
import pandas as pd
from src.ml_models_registry import (
    MODEL_REGISTRY,
    get_all_task_types,
    get_models_by_task,
    get_model_info,
    get_model_categories
)
from src.ml_model_factory import (
    get_model_instance,
    get_all_models_for_task,
    recommend_models,
    validate_model_for_data,
    get_model_comparison_info
)


def test_model_registry_structure():
    """Test that model registry has correct structure."""
    assert isinstance(MODEL_REGISTRY, dict)
    assert len(MODEL_REGISTRY) > 0
    
    # Check main task types exist
    assert 'regression' in MODEL_REGISTRY
    assert 'classification' in MODEL_REGISTRY
    assert 'clustering' in MODEL_REGISTRY
    assert 'dimensionality_reduction' in MODEL_REGISTRY


def test_get_all_task_types():
    """Test getting all task types."""
    task_types = get_all_task_types()
    
    assert isinstance(task_types, list)
    assert len(task_types) >= 4
    assert 'regression' in task_types
    assert 'classification' in task_types


def test_get_models_by_task():
    """Test getting models for a specific task."""
    regression_models = get_models_by_task('regression')
    
    assert isinstance(regression_models, dict)
    assert len(regression_models) > 0
    assert 'linear' in regression_models
    assert 'xgboost' in regression_models


def test_model_metadata_completeness():
    """Test that all models have complete metadata."""
    required_keys = [
        'name', 'model_class', 'category', 'description',
        'pros', 'cons', 'use_cases', 'complexity',
        'training_time', 'prediction_time', 'interpretability',
        'default_params', 'tunable_params',
        'handles_missing', 'handles_categorical', 'min_samples'
    ]
    
    for task_type, models in MODEL_REGISTRY.items():
        for model_key, model_info in models.items():
            for key in required_keys:
                assert key in model_info, f"Model {task_type}/{model_key} missing {key}"


def test_get_model_info():
    """Test getting specific model information."""
    model_info = get_model_info('regression', 'linear')
    
    assert model_info is not None
    assert model_info['name'] == 'Linear Regression'
    assert 'model_class' in model_info
    assert isinstance(model_info['pros'], list)
    assert isinstance(model_info['cons'], list)


def test_get_model_categories():
    """Test getting model categories."""
    categories = get_model_categories('regression')
    
    assert isinstance(categories, list)
    assert len(categories) > 0
    assert 'linear' in categories or 'tree_based' in categories


def test_get_model_instance():
    """Test creating model instance."""
    model = get_model_instance('regression', 'linear')
    
    assert model is not None
    assert hasattr(model, 'fit')
    assert hasattr(model, 'predict')


def test_get_model_instance_with_params():
    """Test creating model instance with custom parameters."""
    model = get_model_instance('regression', 'ridge', {'alpha': 0.5})
    
    assert model is not None
    assert model.alpha == 0.5


def test_get_all_models_for_task():
    """Test getting all model instances for a task."""
    models = get_all_models_for_task('regression')
    
    assert isinstance(models, dict)
    assert len(models) > 0
    assert 'linear' in models
    assert hasattr(models['linear'], 'fit')


def test_recommend_models_basic():
    """Test basic model recommendation."""
    recommendations = recommend_models(
        task_type='regression',
        n_samples=100,
        n_features=5,
        priority='balanced'
    )
    
    assert isinstance(recommendations, list)
    assert len(recommendations) > 0


def test_recommend_models_with_missing_values():
    """Test model recommendation with missing values."""
    recommendations = recommend_models(
        task_type='regression',
        n_samples=100,
        n_features=5,
        has_missing=True,
        priority='balanced'
    )
    
    # Should only recommend models that handle missing values
    for model_key in recommendations:
        model_info = get_model_info('regression', model_key)
        assert model_info['handles_missing'] is True


def test_recommend_models_speed_priority():
    """Test model recommendation with speed priority."""
    recommendations = recommend_models(
        task_type='regression',
        n_samples=100,
        n_features=5,
        priority='speed'
    )
    
    # Should recommend fast models
    for model_key in recommendations:
        model_info = get_model_info('regression', model_key)
        assert model_info['training_time'] in ['very_fast', 'fast']


def test_validate_model_for_data_valid():
    """Test model validation with valid data."""
    is_valid, message = validate_model_for_data(
        task_type='regression',
        model_key='linear',
        n_samples=100
    )
    
    assert is_valid is True
    assert 'suitable' in message.lower()


def test_validate_model_for_data_insufficient_samples():
    """Test model validation with insufficient samples."""
    is_valid, message = validate_model_for_data(
        task_type='regression',
        model_key='xgboost',
        n_samples=10  # XGBoost needs 100+
    )
    
    assert is_valid is False
    assert 'insufficient' in message.lower() or 'samples' in message.lower()


def test_validate_model_for_data_missing_values():
    """Test model validation with missing values."""
    is_valid, message = validate_model_for_data(
        task_type='regression',
        model_key='linear',  # Doesn't handle missing
        n_samples=100,
        has_missing=True
    )
    
    assert is_valid is False
    assert 'missing' in message.lower()


def test_get_model_comparison_info():
    """Test getting model comparison table."""
    comparison_df = get_model_comparison_info('regression')
    
    assert isinstance(comparison_df, pd.DataFrame)
    assert len(comparison_df) > 0
    assert 'Model' in comparison_df.columns
    assert 'Category' in comparison_df.columns
    assert 'Complexity' in comparison_df.columns


def test_all_regression_models_instantiate():
    """Test that all regression models can be instantiated."""
    models = get_models_by_task('regression')
    
    for model_key in models.keys():
        model = get_model_instance('regression', model_key)
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')


def test_all_classification_models_instantiate():
    """Test that all classification models can be instantiated."""
    models = get_models_by_task('classification')
    
    for model_key in models.keys():
        model = get_model_instance('classification', model_key)
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')


def test_all_clustering_models_instantiate():
    """Test that all clustering models can be instantiated."""
    models = get_models_by_task('clustering')
    
    for model_key in models.keys():
        model = get_model_instance('clustering', model_key)
        assert model is not None
        assert hasattr(model, 'fit')


def test_model_count():
    """Test that we have the expected number of models."""
    regression_count = len(get_models_by_task('regression'))
    classification_count = len(get_models_by_task('classification'))
    clustering_count = len(get_models_by_task('clustering'))
    dim_reduction_count = len(get_models_by_task('dimensionality_reduction'))
    
    # Core 15 models
    assert regression_count >= 5
    assert classification_count >= 5
    assert clustering_count >= 3
    assert dim_reduction_count >= 2
    
    total = regression_count + classification_count + clustering_count + dim_reduction_count
    assert total >= 15

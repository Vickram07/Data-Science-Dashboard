import pytest
import pandas as pd
import numpy as np
from src.ml_automl import AutoML

@pytest.fixture
def sample_regression_data():
    np.random.seed(42)
    X = pd.DataFrame({
        'f1': np.random.randn(100),
        'f2': np.random.randn(100),
        'f3': np.random.randn(100)
    })
    y = pd.Series(2 * X['f1'] + 3 * X['f2'] + np.random.randn(100) * 0.1, name='target')
    df = pd.concat([X, y], axis=1)
    
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    X_train = train_df[['f1', 'f2', 'f3']]
    y_train = train_df['target']
    X_test = test_df[['f1', 'f2', 'f3']]
    y_test = test_df['target']
    
    return X_train, X_test, y_train, y_test

def test_automl_creation():
    automl = AutoML(n_jobs=2)
    assert automl is not None
    assert automl.n_jobs == 2

def test_train_all_regression_models(sample_regression_data):
    X_train, X_test, y_train, y_test = sample_regression_data
    
    automl = AutoML(n_jobs=2)
    results = automl.train_all_models(
        'regression', X_train, y_train, X_test, y_test,
        models_to_train=['linear', 'ridge']  # Just test 2 models for speed
    )
    
    assert len(results) == 2
    assert 'linear' in results
    assert results['linear']['success'] is True

def test_get_best_model(sample_regression_data):
    X_train, X_test, y_train, y_test = sample_regression_data
    
    automl = AutoML(n_jobs=2)
    automl.train_all_models(
        'regression', X_train, y_train, X_test, y_test,
        models_to_train=['linear', 'ridge']
    )
    
    best = automl.get_best_model(metric='r2')
    assert best is not None
    assert 'model_info' in best
    assert best['test_metrics']['r2'] > 0.5

def test_get_comparison_table(sample_regression_data):
    X_train, X_test, y_train, y_test = sample_regression_data
    
    automl = AutoML(n_jobs=2)
    automl.train_all_models(
        'regression', X_train, y_train, X_test, y_test,
        models_to_train=['linear', 'ridge']
    )
    
    table = automl.get_comparison_table()
    assert len(table) == 2
    assert 'Model' in table.columns
    assert 'R2' in table.columns

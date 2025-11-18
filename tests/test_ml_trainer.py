import pytest
import pandas as pd
import numpy as np
from src.ml_trainer import MLTrainer

@pytest.fixture
def sample_regression_data():
    np.random.seed(42)
    X = pd.DataFrame({
        'f1': np.random.randn(100),
        'f2': np.random.randn(100),
        'f3': np.random.randn(100)
    })
    y = pd.Series(2 * X['f1'] + 3 * X['f2'] + np.random.randn(100) * 0.1, name='target')
    return pd.concat([X, y], axis=1)

def test_trainer_creation():
    trainer = MLTrainer()
    assert trainer is not None
    assert len(trainer.history.history) == 0

def test_prepare_data(sample_regression_data):
    trainer = MLTrainer()
    X_train, X_test, y_train, y_test, scaler = trainer.prepare_data(
        sample_regression_data, 'target', ['f1', 'f2', 'f3']
    )
    assert len(X_train) == 80
    assert len(X_test) == 20
    assert scaler is not None

def test_train_linear_regression(sample_regression_data):
    trainer = MLTrainer()
    X_train, X_test, y_train, y_test, _ = trainer.prepare_data(
        sample_regression_data, 'target', ['f1', 'f2', 'f3']
    )
    result = trainer.train_regression_model('linear', X_train, y_train, X_test, y_test)
    assert 'model' in result
    assert 'test_metrics' in result
    assert result['test_metrics']['r2'] > 0.5

import pytest
import pandas as pd
import numpy as np
from src.ml_feature_engineering import FeatureEngineer

@pytest.fixture
def sample_data():
    np.random.seed(42)
    return pd.DataFrame({
        'f1': np.random.randn(100),
        'f2': np.random.randn(100),
        'f3': np.random.randn(100),
        'target': np.random.randn(100)
    })

def test_feature_engineer_creation():
    fe = FeatureEngineer()
    assert fe is not None

def test_create_polynomial_features(sample_data):
    fe = FeatureEngineer()
    df_poly = fe.create_polynomial_features(sample_data, ['f1', 'f2'], degree=2)
    assert df_poly.shape[1] > sample_data.shape[1]

def test_create_interaction_features(sample_data):
    fe = FeatureEngineer()
    df_inter = fe.create_interaction_features(sample_data, ['f1', 'f2', 'f3'])
    assert 'f1_x_f2' in df_inter.columns

def test_select_features_kbest(sample_data):
    fe = FeatureEngineer()
    X = sample_data[['f1', 'f2', 'f3']]
    y = sample_data['target']
    selected = fe.select_features_kbest(X, y, k=2)
    assert len(selected) == 2

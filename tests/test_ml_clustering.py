import pytest
import pandas as pd
import numpy as np
from src.ml_trainer import MLTrainer

@pytest.fixture
def sample_clustering_data():
    np.random.seed(42)
    # Create 3 clusters
    cluster1 = np.random.randn(30, 3) + [0, 0, 0]
    cluster2 = np.random.randn(30, 3) + [5, 5, 5]
    cluster3 = np.random.randn(30, 3) + [-5, -5, -5]
    X = np.vstack([cluster1, cluster2, cluster3])
    return pd.DataFrame(X, columns=['f1', 'f2', 'f3'])

def test_train_kmeans(sample_clustering_data):
    trainer = MLTrainer()
    result = trainer.train_clustering_model('kmeans', sample_clustering_data, {'n_clusters': 3})
    assert 'labels' in result
    assert 'metrics' in result
    assert result['metrics']['n_clusters'] == 3
    assert len(result['labels']) == 90

def test_train_pca(sample_clustering_data):
    trainer = MLTrainer()
    result = trainer.train_dimensionality_reduction('pca', sample_clustering_data, {'n_components': 2})
    assert 'X_transformed' in result
    assert result['X_transformed'].shape[1] == 2
    assert 'explained_variance' in result['metrics']

def test_find_optimal_clusters(sample_clustering_data):
    trainer = MLTrainer()
    result = trainer.find_optimal_clusters(sample_clustering_data, max_clusters=5)
    assert 'k_values' in result
    assert 'scores' in result
    assert len(result['scores']) == 4  # k=2 to k=5

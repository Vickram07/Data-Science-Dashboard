import pytest
from src.ml_metadata import ModelMetadata, ModelHistory

def test_metadata_creation():
    m = ModelMetadata('Test', 'regression', 'test')
    assert m.model_name == 'Test'

def test_history():
    h = ModelHistory()
    m = ModelMetadata('Test', 'regression', 'test')
    h.add_model(m)
    assert len(h.history) == 1

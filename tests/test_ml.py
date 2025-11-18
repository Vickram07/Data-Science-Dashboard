"""Unit tests for ML module."""

import pytest
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from src.data import load_csv
from src.ml import (
    prepare_ml_data,
    train_linear_regression,
    calculate_metrics,
    get_feature_importance,
    create_residual_plot,
    export_model_report,
)


class TestMLDataPreparation:
    """Tests for ML data preparation."""

    def test_prepare_ml_data(self):
        """Test train/test split."""
        df = load_csv("tests/fixtures/sample_numeric.csv")
        X_train, X_test, y_train, y_test = prepare_ml_data(df, "target", ["feature1", "feature2"])

        assert len(X_train) > 0
        assert len(X_test) > 0
        assert len(y_train) == len(X_train)
        assert len(y_test) == len(X_test)

        # Check 80/20 split approximately
        total = len(X_train) + len(X_test)
        assert len(X_test) / total < 0.25  # Should be around 20%


class TestModelTraining:
    """Tests for model training."""

    def test_train_linear_regression(self):
        """Test model training."""
        df = load_csv("tests/fixtures/sample_numeric.csv")
        X_train, X_test, y_train, y_test = prepare_ml_data(
            df, "target", ["feature1", "feature2", "feature3"]
        )

        results = train_linear_regression(X_train, y_train, X_test, y_test)

        assert "model" in results
        assert "scaler" in results
        assert "metrics" in results
        assert "y_test" in results
        assert "y_test_pred" in results
        assert "feature_names" in results

    def test_calculate_metrics(self):
        """Test metrics calculation."""
        y_true = pd.Series([1, 2, 3, 4, 5])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2, 4.8])

        metrics = calculate_metrics(y_true, y_pred)

        assert "r2" in metrics
        assert "rmse" in metrics
        assert "mae" in metrics

        # R² should be > -1 and RMSE should be numeric
        assert metrics["r2"] > -1
        assert isinstance(metrics["rmse"], float)
        assert not np.isnan(metrics["rmse"])

    def test_get_feature_importance(self):
        """Test feature importance extraction."""
        df = load_csv("tests/fixtures/sample_numeric.csv")
        X_train, X_test, y_train, y_test = prepare_ml_data(df, "target", ["feature1", "feature2"])

        results = train_linear_regression(X_train, y_train, X_test, y_test)
        importance_df = get_feature_importance(results["model"], results["feature_names"])

        assert isinstance(importance_df, pd.DataFrame)
        assert "feature" in importance_df.columns
        assert "coefficient" in importance_df.columns
        assert len(importance_df) == len(results["feature_names"])


class TestVisualization:
    """Tests for ML visualizations."""

    def test_create_residual_plot(self):
        """Test residual plot creation."""
        y_true = pd.Series([1, 2, 3, 4, 5])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2, 4.8])

        fig = create_residual_plot(y_true, y_pred)

        assert isinstance(fig, go.Figure)
        assert "Residual" in fig.layout.title.text


class TestExport:
    """Tests for model export."""

    def test_export_model_report(self):
        """Test model report export."""
        metrics = {"r2": 0.95, "rmse": 0.5, "mae": 0.3}
        importance_df = pd.DataFrame(
            {"feature": ["feature1", "feature2"], "coefficient": [0.5, 0.3]}
        )

        report = export_model_report(metrics, importance_df)

        assert isinstance(report, str)
        assert "r2" in report
        assert "feature1" in report

        # Verify it's valid JSON
        import json

        parsed = json.loads(report)
        assert "metrics" in parsed
        assert "feature_importance" in parsed

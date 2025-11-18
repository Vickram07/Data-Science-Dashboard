"""Unit tests for data module."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from src.data import load_csv, load_sample_dataset, get_dataset_info, detect_column_types


class TestLoadCSV:
    """Tests for load_csv function."""

    def test_load_csv_from_path(self):
        """Test loading CSV from file path."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5
        assert len(df.columns) == 5
        assert "name" in df.columns

    def test_load_csv_from_pathlib(self):
        """Test loading CSV from Path object."""
        path = Path("tests/fixtures/sample_clean.csv")
        df = load_csv(path)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5

    def test_load_csv_invalid_file(self):
        """Test loading non-existent file raises error."""
        with pytest.raises(Exception):
            load_csv("nonexistent_file.csv")


class TestLoadSampleDataset:
    """Tests for load_sample_dataset function."""

    def test_load_sample_dataset(self):
        """Test loading bundled sample dataset."""
        df = load_sample_dataset()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert len(df.columns) > 0


class TestGetDatasetInfo:
    """Tests for get_dataset_info function."""

    def test_get_dataset_info_clean(self):
        """Test dataset info extraction with clean data."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        info = get_dataset_info(df)

        assert info["rows"] == 5
        assert info["columns"] == 5
        assert info["total_missing"] == 0
        assert "memory_usage" in info
        assert len(info["column_info"]) == 5

    def test_get_dataset_info_missing(self):
        """Test dataset info extraction with missing values."""
        df = load_csv("tests/fixtures/sample_missing.csv")
        info = get_dataset_info(df)

        assert info["rows"] == 5
        assert info["total_missing"] > 0

        # Check column info structure
        for col_info in info["column_info"]:
            assert "name" in col_info
            assert "dtype" in col_info
            assert "missing_count" in col_info
            assert "missing_percent" in col_info
            assert "unique_count" in col_info


class TestDetectColumnTypes:
    """Tests for detect_column_types function."""

    def test_detect_column_types_numeric(self):
        """Test column type detection with numeric data."""
        df = load_csv("tests/fixtures/sample_numeric.csv")
        col_types = detect_column_types(df)

        assert "numeric" in col_types
        assert "categorical" in col_types
        assert "datetime" in col_types

        # All columns should be numeric
        assert len(col_types["numeric"]) > 0

    def test_detect_column_types_mixed(self):
        """Test column type detection with mixed data."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        col_types = detect_column_types(df)

        # Should have both numeric and categorical
        assert len(col_types["numeric"]) > 0
        assert len(col_types["categorical"]) > 0

    def test_detect_column_types_structure(self):
        """Test that detect_column_types returns correct structure."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        col_types = detect_column_types(df)

        assert isinstance(col_types, dict)
        assert set(col_types.keys()) == {"numeric", "categorical", "datetime"}
        assert all(isinstance(v, list) for v in col_types.values())


from src.data import (
    get_missing_value_summary,
    drop_na_rows,
    fill_na,
    rename_columns,
    apply_filters,
    export_to_csv,
)


class TestMissingValueHandling:
    """Tests for missing value handling functions."""

    def test_get_missing_value_summary(self):
        """Test missing value summary generation."""
        df = load_csv("tests/fixtures/sample_missing.csv")
        summary = get_missing_value_summary(df)

        assert isinstance(summary, pd.DataFrame)
        assert "column" in summary.columns
        assert "missing_count" in summary.columns
        assert "missing_percent" in summary.columns
        assert len(summary) == len(df.columns)

    def test_drop_na_rows(self):
        """Test dropping rows with missing values."""
        df = load_csv("tests/fixtures/sample_missing.csv")
        original_len = len(df)

        df_clean = drop_na_rows(df)

        assert len(df_clean) < original_len
        assert df_clean.isnull().sum().sum() == 0

    def test_fill_na_mean(self):
        """Test filling missing values with mean."""
        df = load_csv("tests/fixtures/sample_missing.csv")
        df_filled = fill_na(df, strategy="mean")

        # Check numeric columns have no missing values
        numeric_cols = df_filled.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            assert df_filled[col].isnull().sum() == 0

    def test_fill_na_median(self):
        """Test filling missing values with median."""
        df = load_csv("tests/fixtures/sample_missing.csv")
        df_filled = fill_na(df, strategy="median")

        numeric_cols = df_filled.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            assert df_filled[col].isnull().sum() == 0

    def test_fill_na_mode(self):
        """Test filling missing values with mode."""
        df = load_csv("tests/fixtures/sample_missing.csv")
        df_filled = fill_na(df, strategy="mode")

        numeric_cols = df_filled.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            assert df_filled[col].isnull().sum() == 0

    def test_fill_na_invalid_strategy(self):
        """Test that invalid strategy raises error."""
        df = load_csv("tests/fixtures/sample_clean.csv")

        with pytest.raises(ValueError):
            fill_na(df, strategy="invalid")


class TestColumnRenaming:
    """Tests for column renaming functionality."""

    def test_rename_columns(self):
        """Test renaming columns."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        mapping = {"name": "employee_name", "age": "employee_age"}

        df_renamed = rename_columns(df, mapping)

        assert "employee_name" in df_renamed.columns
        assert "employee_age" in df_renamed.columns
        assert "name" not in df_renamed.columns
        assert "age" not in df_renamed.columns

    def test_rename_columns_duplicate(self):
        """Test that duplicate names raise error."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        mapping = {"name": "id", "age": "salary"}  # 'id' already exists

        with pytest.raises(ValueError):
            rename_columns(df, mapping)


class TestFiltering:
    """Tests for filtering functionality."""

    def test_apply_numeric_filter(self):
        """Test numeric range filtering."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        filters = {"numeric": {"age": (30, 40)}}

        df_filtered = apply_filters(df, filters)

        assert len(df_filtered) < len(df)
        assert df_filtered["age"].min() >= 30
        assert df_filtered["age"].max() <= 40

    def test_apply_categorical_filter(self):
        """Test categorical filtering."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        filters = {"categorical": {"department": ["Engineering", "Sales"]}}

        df_filtered = apply_filters(df, filters)

        assert len(df_filtered) <= len(df)
        assert all(df_filtered["department"].isin(["Engineering", "Sales"]))

    def test_apply_combined_filters(self):
        """Test combining multiple filters."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        filters = {"numeric": {"age": (25, 35)}, "categorical": {"department": ["Engineering"]}}

        df_filtered = apply_filters(df, filters)

        assert len(df_filtered) <= len(df)
        assert df_filtered["age"].min() >= 25
        assert df_filtered["age"].max() <= 35
        assert all(df_filtered["department"] == "Engineering")


class TestExport:
    """Tests for export functionality."""

    def test_export_to_csv(self):
        """Test CSV export."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        csv_bytes = export_to_csv(df)

        assert isinstance(csv_bytes, bytes)
        assert len(csv_bytes) > 0

        # Verify it can be read back
        from io import BytesIO

        df_reloaded = pd.read_csv(BytesIO(csv_bytes))
        assert len(df_reloaded) == len(df)
        assert list(df_reloaded.columns) == list(df.columns)

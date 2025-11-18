"""Data loading, cleaning, and filtering utilities."""

import pandas as pd
import numpy as np
from typing import Union, Dict, List, Tuple
from pathlib import Path


def load_csv(file_source: Union[str, Path, object]) -> pd.DataFrame:
    """
    Load CSV from file path or uploaded file object.

    Args:
        file_source: File path (str/Path) or Streamlit UploadedFile object

    Returns:
        pd.DataFrame: Loaded dataframe

    Raises:
        pd.errors.EmptyDataError: If file is empty
        pd.errors.ParserError: If file cannot be parsed
        Exception: For other file loading errors
    """
    try:
        # Check if it's a file path or uploaded file object
        if isinstance(file_source, (str, Path)):
            df = pd.read_csv(file_source)
        else:
            # Assume it's a Streamlit UploadedFile object
            df = pd.read_csv(file_source)

        if df.empty:
            raise pd.errors.EmptyDataError("The uploaded file is empty.")

        return df

    except pd.errors.EmptyDataError:
        raise
    except pd.errors.ParserError:
        raise pd.errors.ParserError("Unable to parse CSV. Check file format.")
    except Exception as e:
        raise Exception(f"Error loading file: {str(e)}")


def load_sample_dataset() -> pd.DataFrame:
    """
    Load bundled sample dataset.

    Returns:
        pd.DataFrame: Sample dataframe

    Raises:
        FileNotFoundError: If sample dataset not found
    """
    sample_path = Path("data/sample_data.csv")

    if not sample_path.exists():
        raise FileNotFoundError(
            f"Sample dataset not found at {sample_path}. "
            "Run scripts/generate_sample_data.py to create it."
        )

    return load_csv(sample_path)


def get_dataset_info(df: pd.DataFrame) -> Dict:
    """
    Extract basic dataset information.

    Args:
        df: Input dataframe

    Returns:
        dict: Dataset metadata including rows, columns, missing values, dtypes
    """
    info = {
        "rows": len(df),
        "columns": len(df.columns),
        "total_missing": int(df.isnull().sum().sum()),
        "memory_usage": f"{df.memory_usage(deep=True).sum() / 1024:.2f} KB",
        "column_info": [],
    }

    for col in df.columns:
        col_info = {
            "name": col,
            "dtype": str(df[col].dtype),
            "missing_count": int(df[col].isnull().sum()),
            "missing_percent": float(df[col].isnull().sum() / len(df) * 100),
            "unique_count": int(df[col].nunique()),
        }
        info["column_info"].append(col_info)

    return info


def detect_column_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Classify columns as numeric, categorical, or datetime.

    Args:
        df: Input dataframe

    Returns:
        dict: Dictionary with keys 'numeric', 'categorical', 'datetime'
              containing lists of column names
    """
    column_types = {"numeric": [], "categorical": [], "datetime": []}

    for col in df.columns:
        # Check for datetime
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            column_types["datetime"].append(col)
        # Try to convert to datetime if it looks like a date
        elif df[col].dtype == "object":
            try:
                pd.to_datetime(df[col], errors="raise")
                column_types["datetime"].append(col)
            except (ValueError, TypeError):
                # Check if it's numeric or categorical
                if df[col].nunique() / len(df) < 0.05 or df[col].nunique() < 20:
                    column_types["categorical"].append(col)
                else:
                    column_types["categorical"].append(col)
        # Numeric types
        elif pd.api.types.is_numeric_dtype(df[col]):
            # Consider as categorical if few unique values
            if df[col].nunique() < 10 and df[col].nunique() / len(df) < 0.05:
                column_types["categorical"].append(col)
            else:
                column_types["numeric"].append(col)
        else:
            column_types["categorical"].append(col)

    return column_types


def get_missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate summary of missing values per column.

    Args:
        df: Input dataframe

    Returns:
        pd.DataFrame: Summary with columns: column, missing_count, missing_percent
    """
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": [df[col].isnull().sum() for col in df.columns],
            "missing_percent": [df[col].isnull().sum() / len(df) * 100 for col in df.columns],
        }
    )

    # Sort by missing count descending
    summary = summary.sort_values("missing_count", ascending=False)
    summary = summary.reset_index(drop=True)

    return summary


def drop_na_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows with any missing values.

    Args:
        df: Input dataframe

    Returns:
        pd.DataFrame: Dataframe with rows containing NaN removed
    """
    return df.dropna()


def fill_na(df: pd.DataFrame, strategy: str = "mean") -> pd.DataFrame:
    """
    Fill missing values using specified strategy.

    Args:
        df: Input dataframe
        strategy: Fill strategy - 'mean', 'median', or 'mode'

    Returns:
        pd.DataFrame: Dataframe with missing values filled

    Raises:
        ValueError: If strategy is not valid
    """
    if strategy not in ["mean", "median", "mode"]:
        raise ValueError(f"Invalid strategy: {strategy}. Must be 'mean', 'median', or 'mode'")

    df_filled = df.copy()

    # Get numeric columns
    numeric_cols = df_filled.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if df_filled[col].isnull().any():
            if strategy == "mean":
                fill_value = df_filled[col].mean()
            elif strategy == "median":
                fill_value = df_filled[col].median()
            elif strategy == "mode":
                mode_values = df_filled[col].mode()
                fill_value = mode_values[0] if len(mode_values) > 0 else df_filled[col].mean()

            df_filled[col].fillna(fill_value, inplace=True)

    # For categorical columns, use mode
    categorical_cols = df_filled.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        if df_filled[col].isnull().any():
            mode_values = df_filled[col].mode()
            if len(mode_values) > 0:
                df_filled[col].fillna(mode_values[0], inplace=True)

    return df_filled


def rename_columns(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    """
    Rename columns based on mapping dictionary.

    Args:
        df: Input dataframe
        mapping: Dictionary mapping old column names to new names

    Returns:
        pd.DataFrame: Dataframe with renamed columns

    Raises:
        ValueError: If mapping creates duplicate column names
    """
    df_renamed = df.copy()

    # Check for duplicates after renaming
    new_columns = [mapping.get(col, col) for col in df_renamed.columns]
    if len(new_columns) != len(set(new_columns)):
        raise ValueError("Renaming would create duplicate column names")

    df_renamed.rename(columns=mapping, inplace=True)

    return df_renamed


def apply_filters(df: pd.DataFrame, filters: Dict) -> pd.DataFrame:
    """
    Apply filters to dataframe.

    Args:
        df: Input dataframe
        filters: Dictionary with keys 'numeric', 'categorical', 'datetime'
                containing filter specifications

    Returns:
        pd.DataFrame: Filtered dataframe
    """
    df_filtered = df.copy()

    # Apply numeric filters
    if "numeric" in filters:
        for col, (min_val, max_val) in filters["numeric"].items():
            if col in df_filtered.columns:
                df_filtered = df_filtered[
                    (df_filtered[col] >= min_val) & (df_filtered[col] <= max_val)
                ]

    # Apply categorical filters
    if "categorical" in filters:
        for col, selected_values in filters["categorical"].items():
            if col in df_filtered.columns and selected_values:
                df_filtered = df_filtered[df_filtered[col].isin(selected_values)]

    # Apply datetime filters
    if "datetime" in filters:
        for col, (start_date, end_date) in filters["datetime"].items():
            if col in df_filtered.columns:
                # Convert column to datetime if not already
                if not pd.api.types.is_datetime64_any_dtype(df_filtered[col]):
                    df_filtered[col] = pd.to_datetime(df_filtered[col])

                df_filtered = df_filtered[
                    (df_filtered[col] >= pd.to_datetime(start_date))
                    & (df_filtered[col] <= pd.to_datetime(end_date))
                ]

    return df_filtered


def export_to_csv(df: pd.DataFrame) -> bytes:
    """
    Convert dataframe to CSV bytes for download.

    Args:
        df: Input dataframe

    Returns:
        bytes: CSV data as bytes
    """
    return df.to_csv(index=False).encode("utf-8")

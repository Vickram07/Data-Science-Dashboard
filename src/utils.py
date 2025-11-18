"""Utility functions."""

import pandas as pd
from datetime import datetime


def validate_dataframe(df: pd.DataFrame) -> bool:
    """
    Check if dataframe is valid and non-empty.

    Args:
        df: Input dataframe

    Returns:
        bool: True if valid, False otherwise
    """
    if df is None:
        return False
    if not isinstance(df, pd.DataFrame):
        return False
    if df.empty:
        return False
    return True


def format_number(value: float, decimals: int = 2) -> str:
    """
    Format numbers for display.

    Args:
        value: Number to format
        decimals: Number of decimal places

    Returns:
        str: Formatted number string
    """
    return f"{value:,.{decimals}f}"


def get_timestamp() -> str:
    """
    Return formatted current timestamp.

    Returns:
        str: Formatted timestamp
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

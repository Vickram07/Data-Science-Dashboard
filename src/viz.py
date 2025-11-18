"""Visualization utilities using Plotly."""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional, List, Dict


def create_histogram(df: pd.DataFrame, column: str, bins: int = 30) -> go.Figure:
    """
    Create interactive histogram.

    Args:
        df: Input dataframe
        column: Column name for histogram
        bins: Number of bins

    Returns:
        go.Figure: Plotly figure object
    """
    fig = px.histogram(
        df,
        x=column,
        nbins=bins,
        title=f"Distribution of {column}",
        labels={column: column},
        template="plotly_white",
    )

    fig.update_traces(marker_line_width=1, marker_line_color="white")
    fig.update_layout(xaxis_title=column, yaxis_title="Count", hovermode="x unified")

    return fig


def create_boxplot(df: pd.DataFrame, column: str, group_by: Optional[str] = None) -> go.Figure:
    """
    Create boxplot with optional grouping.

    Args:
        df: Input dataframe
        column: Column for boxplot
        group_by: Optional column for grouping

    Returns:
        go.Figure: Plotly figure object
    """
    if group_by:
        fig = px.box(
            df,
            x=group_by,
            y=column,
            title=f"Boxplot of {column} by {group_by}",
            template="plotly_white",
        )
    else:
        fig = px.box(df, y=column, title=f"Boxplot of {column}", template="plotly_white")

    fig.update_layout(yaxis_title=column, hovermode="closest")

    return fig


def create_scatter(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None) -> go.Figure:
    """
    Create scatter plot with optional color encoding.

    Args:
        df: Input dataframe
        x: X-axis column
        y: Y-axis column
        color: Optional column for color encoding

    Returns:
        go.Figure: Plotly figure object
    """
    fig = px.scatter(
        df,
        x=x,
        y=y,
        color=color,
        title=f"Scatter Plot: {y} vs {x}",
        template="plotly_white",
        hover_data=df.columns,
    )

    fig.update_layout(xaxis_title=x, yaxis_title=y, hovermode="closest")

    return fig


def create_line_chart(
    df: pd.DataFrame, x: str, y: str, group_by: Optional[str] = None
) -> go.Figure:
    """
    Create line chart for time series or sequential data.

    Args:
        df: Input dataframe
        x: X-axis column
        y: Y-axis column
        group_by: Optional column for grouping lines

    Returns:
        go.Figure: Plotly figure object
    """
    if group_by:
        fig = px.line(
            df,
            x=x,
            y=y,
            color=group_by,
            title=f"Line Chart: {y} over {x} by {group_by}",
            template="plotly_white",
        )
    else:
        fig = px.line(df, x=x, y=y, title=f"Line Chart: {y} over {x}", template="plotly_white")

    fig.update_layout(xaxis_title=x, yaxis_title=y, hovermode="x unified")

    return fig


def create_bar_chart(df: pd.DataFrame, x: str, y: str, orientation: str = "v") -> go.Figure:
    """
    Create bar chart with vertical or horizontal orientation.

    Args:
        df: Input dataframe
        x: X-axis column
        y: Y-axis column
        orientation: 'v' for vertical, 'h' for horizontal

    Returns:
        go.Figure: Plotly figure object
    """
    fig = px.bar(
        df,
        x=x if orientation == "v" else y,
        y=y if orientation == "v" else x,
        orientation=orientation,
        title=f"Bar Chart: {y} by {x}",
        template="plotly_white",
    )

    fig.update_layout(
        xaxis_title=x if orientation == "v" else y,
        yaxis_title=y if orientation == "v" else x,
        hovermode="closest",
    )

    return fig


def create_correlation_heatmap(df: pd.DataFrame, columns: Optional[List[str]] = None) -> go.Figure:
    """
    Create correlation heatmap for numeric columns.

    Args:
        df: Input dataframe
        columns: Optional list of columns to include

    Returns:
        go.Figure: Plotly figure object
    """
    # Select numeric columns
    if columns:
        numeric_df = df[columns].select_dtypes(include=[np.number])
    else:
        numeric_df = df.select_dtypes(include=[np.number])

    # Calculate correlation matrix
    corr_matrix = numeric_df.corr()

    # Create heatmap
    fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        aspect="auto",
        title="Correlation Heatmap",
        template="plotly_white",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
    )

    fig.update_layout(xaxis_title="Features", yaxis_title="Features")

    return fig


def generate_insights(df: pd.DataFrame) -> Dict:
    """
    Extract insights from dataframe.

    Args:
        df: Input dataframe

    Returns:
        dict: Dictionary containing insights
    """
    insights = {"top_correlations": [], "frequent_categories": [], "summary_stats": {}}

    # Get numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    if len(numeric_cols) >= 2:
        # Calculate correlations
        corr_matrix = df[numeric_cols].corr()

        # Get top correlations (excluding diagonal)
        correlations = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                col1 = corr_matrix.columns[i]
                col2 = corr_matrix.columns[j]
                corr_value = corr_matrix.iloc[i, j]
                if not np.isnan(corr_value):
                    correlations.append((col1, col2, abs(corr_value), corr_value))

        # Sort by absolute correlation
        correlations.sort(key=lambda x: x[2], reverse=True)
        insights["top_correlations"] = [
            f"{col1} ↔ {col2}: {corr:.3f}" for col1, col2, _, corr in correlations[:3]
        ]

    # Get categorical columns
    categorical_cols = df.select_dtypes(include=["object"]).columns

    for col in categorical_cols[:3]:  # Limit to first 3 categorical columns
        value_counts = df[col].value_counts()
        if len(value_counts) > 0:
            top_value = value_counts.index[0]
            top_count = value_counts.iloc[0]
            percentage = (top_count / len(df)) * 100
            insights["frequent_categories"].append(f"{col}: '{top_value}' ({percentage:.1f}%)")

    # Summary statistics
    if len(numeric_cols) > 0:
        insights["summary_stats"] = {
            "numeric_columns": len(numeric_cols),
            "categorical_columns": len(categorical_cols),
            "total_rows": len(df),
        }

    return insights

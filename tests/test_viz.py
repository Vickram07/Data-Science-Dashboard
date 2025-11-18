"""Unit tests for visualization module."""

import pytest
import pandas as pd
import plotly.graph_objects as go
from src.data import load_csv
from src.viz import (
    create_histogram,
    create_boxplot,
    create_scatter,
    create_line_chart,
    create_bar_chart,
    create_correlation_heatmap,
    generate_insights,
)


class TestChartCreation:
    """Tests for chart creation functions."""

    def test_create_histogram(self):
        """Test histogram creation."""
        df = load_csv("tests/fixtures/sample_numeric.csv")
        fig = create_histogram(df, "feature1")

        assert isinstance(fig, go.Figure)
        assert fig.layout.title.text == "Distribution of feature1"

    def test_create_boxplot_no_grouping(self):
        """Test boxplot without grouping."""
        df = load_csv("tests/fixtures/sample_numeric.csv")
        fig = create_boxplot(df, "feature1")

        assert isinstance(fig, go.Figure)
        assert "Boxplot" in fig.layout.title.text

    def test_create_boxplot_with_grouping(self):
        """Test boxplot with grouping."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        fig = create_boxplot(df, "age", group_by="department")

        assert isinstance(fig, go.Figure)
        assert "by" in fig.layout.title.text

    def test_create_scatter(self):
        """Test scatter plot creation."""
        df = load_csv("tests/fixtures/sample_numeric.csv")
        fig = create_scatter(df, "feature1", "target")

        assert isinstance(fig, go.Figure)
        assert "Scatter" in fig.layout.title.text

    def test_create_scatter_with_color(self):
        """Test scatter plot with color encoding."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        fig = create_scatter(df, "age", "salary", color="department")

        assert isinstance(fig, go.Figure)

    def test_create_line_chart(self):
        """Test line chart creation."""
        df = load_csv("tests/fixtures/sample_numeric.csv")
        fig = create_line_chart(df, "id", "target")

        assert isinstance(fig, go.Figure)
        assert "Line Chart" in fig.layout.title.text

    def test_create_bar_chart_vertical(self):
        """Test vertical bar chart."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        fig = create_bar_chart(df, "name", "age", orientation="v")

        assert isinstance(fig, go.Figure)
        assert "Bar Chart" in fig.layout.title.text

    def test_create_bar_chart_horizontal(self):
        """Test horizontal bar chart."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        fig = create_bar_chart(df, "name", "age", orientation="h")

        assert isinstance(fig, go.Figure)

    def test_create_correlation_heatmap(self):
        """Test correlation heatmap creation."""
        df = load_csv("tests/fixtures/sample_numeric.csv")
        fig = create_correlation_heatmap(df)

        assert isinstance(fig, go.Figure)
        assert "Correlation" in fig.layout.title.text

    def test_create_correlation_heatmap_selected_columns(self):
        """Test correlation heatmap with selected columns."""
        df = load_csv("tests/fixtures/sample_numeric.csv")
        fig = create_correlation_heatmap(df, columns=["feature1", "feature2", "target"])

        assert isinstance(fig, go.Figure)


class TestInsightsGeneration:
    """Tests for insights generation."""

    def test_generate_insights_numeric(self):
        """Test insights generation with numeric data."""
        df = load_csv("tests/fixtures/sample_numeric.csv")
        insights = generate_insights(df)

        assert isinstance(insights, dict)
        assert "top_correlations" in insights
        assert "frequent_categories" in insights
        assert "summary_stats" in insights

    def test_generate_insights_mixed(self):
        """Test insights generation with mixed data."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        insights = generate_insights(df)

        assert isinstance(insights, dict)
        assert len(insights["top_correlations"]) >= 0
        assert len(insights["frequent_categories"]) >= 0

    def test_generate_insights_structure(self):
        """Test that insights have correct structure."""
        df = load_csv("tests/fixtures/sample_clean.csv")
        insights = generate_insights(df)

        assert isinstance(insights["top_correlations"], list)
        assert isinstance(insights["frequent_categories"], list)
        assert isinstance(insights["summary_stats"], dict)

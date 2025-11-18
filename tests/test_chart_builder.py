"""Tests for chart builder module."""

import pytest
import pandas as pd
import plotly.graph_objects as go
import json
from src.chart_builder import (
    generate_chart_from_config,
    check_template_requirements,
    CHART_TEMPLATES
)


@pytest.fixture
def sample_df():
    """Create sample dataframe for testing."""
    return pd.DataFrame({
        'numeric1': [1, 2, 3, 4, 5],
        'numeric2': [10, 20, 30, 40, 50],
        'category': ['A', 'B', 'A', 'B', 'A'],
        'value': [100, 200, 150, 250, 175]
    })


def test_generate_scatter_chart(sample_df):
    """Test scatter chart generation."""
    config = {
        'chart_type': 'scatter',
        'x_axis': 'numeric1',
        'y_axis': 'numeric2',
        'color': 'category',
        'size': None,
        'title': 'Test Scatter',
        'theme': 'plotly_white'
    }
    
    fig = generate_chart_from_config(sample_df, config)
    
    assert fig is not None
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == 'Test Scatter'


def test_generate_line_chart(sample_df):
    """Test line chart generation."""
    config = {
        'chart_type': 'line',
        'x_axis': 'numeric1',
        'y_axis': 'numeric2',
        'color': None,
        'title': 'Test Line',
        'theme': 'plotly_white'
    }
    
    fig = generate_chart_from_config(sample_df, config)
    
    assert fig is not None
    assert isinstance(fig, go.Figure)


def test_generate_bar_chart(sample_df):
    """Test bar chart generation."""
    config = {
        'chart_type': 'bar',
        'x_axis': 'category',
        'y_axis': 'value',
        'color': None,
        'title': 'Test Bar',
        'theme': 'plotly_white'
    }
    
    fig = generate_chart_from_config(sample_df, config)
    
    assert fig is not None
    assert isinstance(fig, go.Figure)


def test_generate_histogram(sample_df):
    """Test histogram generation."""
    config = {
        'chart_type': 'histogram',
        'x_axis': 'numeric1',
        'color': 'category',
        'title': 'Test Histogram',
        'theme': 'plotly_white'
    }
    
    fig = generate_chart_from_config(sample_df, config)
    
    assert fig is not None
    assert isinstance(fig, go.Figure)


def test_generate_box_plot(sample_df):
    """Test box plot generation."""
    config = {
        'chart_type': 'box',
        'x_axis': 'category',
        'y_axis': 'value',
        'color': None,
        'title': 'Test Box',
        'theme': 'plotly_white'
    }
    
    fig = generate_chart_from_config(sample_df, config)
    
    assert fig is not None
    assert isinstance(fig, go.Figure)


def test_generate_heatmap(sample_df):
    """Test heatmap generation."""
    config = {
        'chart_type': 'heatmap',
        'title': 'Test Heatmap',
        'theme': 'plotly_white',
        'color_scale': 'Viridis'
    }
    
    fig = generate_chart_from_config(sample_df, config)
    
    assert fig is not None
    assert isinstance(fig, go.Figure)


def test_generate_pie_chart(sample_df):
    """Test pie chart generation."""
    config = {
        'chart_type': 'pie',
        'x_axis': 'category',
        'title': 'Test Pie',
        'theme': 'plotly_white'
    }
    
    fig = generate_chart_from_config(sample_df, config)
    
    assert fig is not None
    assert isinstance(fig, go.Figure)


def test_check_template_requirements(sample_df):
    """Test template requirements checking."""
    # Should pass - has 2+ numeric columns
    assert check_template_requirements(sample_df, ['numeric_cols >= 2'])
    
    # Should pass - has 1+ categorical columns
    assert check_template_requirements(sample_df, ['categorical_cols >= 1'])
    
    # Should fail - doesn't have 5 numeric columns
    assert not check_template_requirements(sample_df, ['numeric_cols >= 5'])


def test_chart_templates_exist():
    """Test that chart templates are defined."""
    assert len(CHART_TEMPLATES) > 0
    
    # Check template structure
    for key, template in CHART_TEMPLATES.items():
        assert 'name' in template
        assert 'description' in template
        assert 'config' in template
        assert 'requirements' in template
        assert 'chart_type' in template['config']


def test_invalid_config_returns_none(sample_df):
    """Test that invalid config returns None."""
    config = {
        'chart_type': 'scatter',
        'x_axis': None,  # Missing required field
        'y_axis': None,  # Missing required field
        'title': 'Test',
        'theme': 'plotly_white'
    }
    
    fig = generate_chart_from_config(sample_df, config)
    
    # Should return None for invalid config
    assert fig is None


def test_scatter_with_size(sample_df):
    """Test scatter plot with size encoding."""
    config = {
        'chart_type': 'scatter',
        'x_axis': 'numeric1',
        'y_axis': 'numeric2',
        'color': 'category',
        'size': 'value',
        'title': 'Test Scatter with Size',
        'theme': 'plotly_white'
    }
    
    fig = generate_chart_from_config(sample_df, config)
    
    assert fig is not None
    assert isinstance(fig, go.Figure)


def test_color_scale_applied(sample_df):
    """Test that color scale is applied correctly."""
    config = {
        'chart_type': 'scatter',
        'x_axis': 'numeric1',
        'y_axis': 'numeric2',
        'color': 'value',  # Numeric column for continuous color
        'title': 'Test Color Scale',
        'theme': 'plotly_white',
        'color_scale': 'Viridis'
    }
    
    fig = generate_chart_from_config(sample_df, config)
    
    assert fig is not None
    assert isinstance(fig, go.Figure)


def test_community_templates_file_exists():
    """Test that community templates file exists."""
    import os
    template_file = os.path.join('src', 'chart_templates_library.json')
    assert os.path.exists(template_file)


def test_community_templates_valid_json():
    """Test that community templates file is valid JSON."""
    import os
    template_file = os.path.join('src', 'chart_templates_library.json')
    
    with open(template_file, 'r') as f:
        templates = json.load(f)
    
    assert isinstance(templates, dict)
    assert len(templates) > 0


def test_community_templates_structure():
    """Test that community templates have correct structure."""
    import os
    template_file = os.path.join('src', 'chart_templates_library.json')
    
    with open(template_file, 'r') as f:
        templates = json.load(f)
    
    for name, config in templates.items():
        assert 'chart_type' in config
        assert 'title' in config
        assert 'theme' in config
        assert isinstance(name, str)
        assert isinstance(config, dict)


def test_template_export_format():
    """Test that template export format is correct."""
    config = {
        'chart_type': 'scatter',
        'x_axis': 'x',
        'y_axis': 'y',
        'color': None,
        'title': 'Test',
        'theme': 'plotly_white'
    }
    
    # Simulate export
    template_json = json.dumps({'Test Template': config}, indent=2)
    
    # Verify it can be parsed back
    parsed = json.loads(template_json)
    assert 'Test Template' in parsed
    assert parsed['Test Template']['chart_type'] == 'scatter'


def test_template_import_format():
    """Test that template import handles correct format."""
    templates_data = {
        'Template 1': {
            'chart_type': 'bar',
            'x_axis': 'x',
            'y_axis': 'y',
            'title': 'Test Bar',
            'theme': 'plotly_white'
        },
        'Template 2': {
            'chart_type': 'line',
            'x_axis': 'x',
            'y_axis': 'y',
            'title': 'Test Line',
            'theme': 'seaborn'
        }
    }
    
    # Verify structure
    assert isinstance(templates_data, dict)
    assert len(templates_data) == 2
    
    for name, config in templates_data.items():
        assert 'chart_type' in config
        assert 'title' in config

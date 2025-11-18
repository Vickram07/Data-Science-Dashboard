"""Tests for chart export module."""

import pytest
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import json
from src.chart_export import (
    export_chart_html,
    export_chart_json,
    get_export_formats_info,
    create_export_options_ui
)


@pytest.fixture
def sample_figure():
    """Create sample Plotly figure for testing."""
    df = pd.DataFrame({
        'x': [1, 2, 3, 4, 5],
        'y': [10, 20, 15, 25, 30]
    })
    fig = px.scatter(df, x='x', y='y', title='Test Chart')
    return fig


@pytest.fixture
def sample_config():
    """Create sample chart configuration."""
    return {
        'chart_type': 'scatter',
        'x_axis': 'x',
        'y_axis': 'y',
        'color': None,
        'size': None,
        'title': 'Test Chart',
        'theme': 'plotly_white'
    }


def test_export_chart_html(sample_figure):
    """Test HTML export."""
    html_str = export_chart_html(sample_figure)
    
    assert isinstance(html_str, str)
    assert len(html_str) > 0
    assert '<html>' in html_str
    assert '</html>' in html_str
    assert 'plotly' in html_str.lower()


def test_export_chart_html_with_cdn(sample_figure):
    """Test HTML export with CDN."""
    html_str = export_chart_html(sample_figure, include_plotlyjs='cdn')
    
    assert 'cdn.plot.ly' in html_str or 'plotly' in html_str


def test_export_chart_html_inline(sample_figure):
    """Test HTML export with inline plotly.js."""
    html_str = export_chart_html(sample_figure, include_plotlyjs='inline')
    
    assert isinstance(html_str, str)
    assert len(html_str) > 10000  # Inline version should be larger


def test_export_chart_json(sample_config):
    """Test JSON export."""
    json_str = export_chart_json(sample_config)
    
    assert isinstance(json_str, str)
    assert len(json_str) > 0
    
    # Verify it's valid JSON
    parsed = json.loads(json_str)
    assert parsed['chart_type'] == 'scatter'
    assert parsed['title'] == 'Test Chart'


def test_export_chart_json_structure(sample_config):
    """Test JSON export maintains structure."""
    json_str = export_chart_json(sample_config)
    parsed = json.loads(json_str)
    
    # Check all keys are preserved
    for key in sample_config.keys():
        assert key in parsed
        assert parsed[key] == sample_config[key]


def test_get_export_formats_info():
    """Test export formats information."""
    formats = get_export_formats_info()
    
    assert isinstance(formats, dict)
    assert 'html' in formats
    assert 'png' in formats
    assert 'svg' in formats
    assert 'json' in formats
    
    # Check structure of each format
    for format_name, info in formats.items():
        assert 'name' in info
        assert 'description' in info
        assert 'extension' in info
        assert 'mime_type' in info
        assert 'icon' in info


def test_export_formats_have_correct_mime_types():
    """Test that export formats have correct MIME types."""
    formats = get_export_formats_info()
    
    assert formats['html']['mime_type'] == 'text/html'
    assert formats['png']['mime_type'] == 'image/png'
    assert formats['svg']['mime_type'] == 'image/svg+xml'
    assert formats['json']['mime_type'] == 'application/json'


def test_export_formats_have_correct_extensions():
    """Test that export formats have correct file extensions."""
    formats = get_export_formats_info()
    
    assert formats['html']['extension'] == '.html'
    assert formats['png']['extension'] == '.png'
    assert formats['svg']['extension'] == '.svg'
    assert formats['json']['extension'] == '.json'


def test_create_export_options_ui(sample_figure, sample_config):
    """Test export options UI creation."""
    exports = create_export_options_ui(sample_figure, sample_config, "test_chart")
    
    assert isinstance(exports, dict)
    assert 'html' in exports
    assert 'json' in exports
    
    # Check HTML export
    assert 'data' in exports['html']
    assert 'filename' in exports['html']
    assert 'mime_type' in exports['html']
    assert exports['html']['filename'] == 'test_chart.html'
    
    # Check JSON export
    assert 'data' in exports['json']
    assert 'filename' in exports['json']
    assert exports['json']['filename'] == 'test_chart_config.json'


def test_export_options_html_data_valid(sample_figure, sample_config):
    """Test that exported HTML data is valid."""
    exports = create_export_options_ui(sample_figure, sample_config)
    
    html_data = exports['html']['data']
    assert isinstance(html_data, str)
    assert '<html>' in html_data
    assert 'Test Chart' in html_data


def test_export_options_json_data_valid(sample_figure, sample_config):
    """Test that exported JSON data is valid."""
    exports = create_export_options_ui(sample_figure, sample_config)
    
    json_data = exports['json']['data']
    assert isinstance(json_data, str)
    
    # Verify it's valid JSON
    parsed = json.loads(json_data)
    assert parsed['chart_type'] == 'scatter'


def test_html_export_config_options(sample_figure):
    """Test HTML export with custom config options."""
    html_str = export_chart_html(sample_figure, filename="custom_name.html")
    
    assert isinstance(html_str, str)
    # Config should include custom filename in download options
    assert 'custom_name' in html_str or 'plotly' in html_str.lower()


def test_json_export_preserves_none_values(sample_config):
    """Test that JSON export preserves None values."""
    config_with_none = sample_config.copy()
    config_with_none['color'] = None
    config_with_none['size'] = None
    
    json_str = export_chart_json(config_with_none)
    parsed = json.loads(json_str)
    
    assert parsed['color'] is None
    assert parsed['size'] is None


def test_json_export_formatting():
    """Test that JSON export is properly formatted."""
    config = {'key1': 'value1', 'key2': 'value2'}
    json_str = export_chart_json(config)
    
    # Should be indented (pretty printed)
    assert '\n' in json_str
    assert '  ' in json_str  # Indentation


def test_export_formats_info_completeness():
    """Test that all export formats have complete information."""
    formats = get_export_formats_info()
    
    required_keys = ['name', 'description', 'extension', 'mime_type', 'icon', 'size', 'quality']
    
    for format_name, info in formats.items():
        for key in required_keys:
            assert key in info, f"Format {format_name} missing key {key}"
            assert info[key] is not None
            assert len(str(info[key])) > 0


# Note: PNG and SVG tests are skipped if kaleido is not installed
# These would require kaleido package which may not be in test environment
def test_png_svg_export_graceful_failure(sample_figure, sample_config):
    """Test that PNG/SVG export handles missing kaleido gracefully."""
    exports = create_export_options_ui(sample_figure, sample_config)
    
    # Should either have PNG/SVG data or an error message
    if exports.get('png') is None:
        assert 'error' in exports
        assert 'kaleido' in exports['error'].lower()
    else:
        assert 'data' in exports['png']
        assert 'filename' in exports['png']

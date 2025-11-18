"""Chart export utilities for various formats."""

import plotly.graph_objects as go
import json
from typing import Dict, Optional
import base64


def export_chart_html(
    fig: go.Figure, 
    filename: str = "chart.html",
    include_plotlyjs: str = "cdn"
) -> str:
    """
    Export chart as interactive HTML.
    
    Args:
        fig: Plotly figure
        filename: Output filename
        include_plotlyjs: How to include plotly.js ('cdn', 'inline', or False)
        
    Returns:
        HTML string
    """
    html_str = fig.to_html(
        include_plotlyjs=include_plotlyjs,
        full_html=True,
        config={
            'displayModeBar': True,
            'displaylogo': False,
            'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
            'toImageButtonOptions': {
                'format': 'png',
                'filename': filename.replace('.html', ''),
                'height': 1080,
                'width': 1920,
                'scale': 2
            }
        }
    )
    return html_str


def export_chart_json(config: Dict) -> str:
    """
    Export chart configuration as JSON.
    
    Args:
        config: Chart configuration dictionary
        
    Returns:
        JSON string
    """
    return json.dumps(config, indent=2)


def get_chart_image_bytes(
    fig: go.Figure,
    format: str = "png",
    width: int = 1920,
    height: int = 1080,
    scale: int = 2
) -> bytes:
    """
    Get chart as image bytes (PNG or SVG).
    
    Args:
        fig: Plotly figure
        format: Image format ('png', 'svg', 'jpeg', 'webp')
        width: Image width in pixels
        height: Image height in pixels
        scale: Scale factor for higher resolution (PNG only)
        
    Returns:
        Image bytes
    """
    try:
        if format.lower() == 'svg':
            # SVG export (vector format)
            img_bytes = fig.to_image(
                format='svg',
                width=width,
                height=height
            )
        else:
            # Raster formats (PNG, JPEG, WEBP)
            img_bytes = fig.to_image(
                format=format.lower(),
                width=width,
                height=height,
                scale=scale
            )
        return img_bytes
    except Exception as e:
        # Fallback if kaleido is not available
        raise RuntimeError(
            f"Image export failed: {str(e)}. "
            "Please install kaleido: pip install kaleido"
        )


def export_chart_png_high_res(
    fig: go.Figure,
    width: int = 3840,
    height: int = 2160,
    scale: int = 2
) -> bytes:
    """
    Export chart as high-resolution PNG (4K by default).
    
    Args:
        fig: Plotly figure
        width: Image width (default 3840 for 4K)
        height: Image height (default 2160 for 4K)
        scale: Additional scale factor
        
    Returns:
        PNG bytes
    """
    return get_chart_image_bytes(fig, 'png', width, height, scale)


def export_chart_svg(
    fig: go.Figure,
    width: int = 1920,
    height: int = 1080
) -> bytes:
    """
    Export chart as SVG (vector format).
    
    Args:
        fig: Plotly figure
        width: SVG width
        height: SVG height
        
    Returns:
        SVG bytes
    """
    return get_chart_image_bytes(fig, 'svg', width, height)


def get_export_formats_info() -> Dict:
    """
    Get information about available export formats.
    
    Returns:
        Dictionary with format information
    """
    return {
        'html': {
            'name': 'HTML (Interactive)',
            'description': 'Fully interactive chart with zoom, pan, and hover',
            'extension': '.html',
            'mime_type': 'text/html',
            'icon': '📄',
            'size': 'Small-Medium',
            'quality': 'Interactive'
        },
        'png': {
            'name': 'PNG (High Resolution)',
            'description': 'Static image, great for presentations and documents',
            'extension': '.png',
            'mime_type': 'image/png',
            'icon': '🖼️',
            'size': 'Medium',
            'quality': 'High (4K)'
        },
        'svg': {
            'name': 'SVG (Vector)',
            'description': 'Scalable vector graphics, perfect for print',
            'extension': '.svg',
            'mime_type': 'image/svg+xml',
            'icon': '📐',
            'size': 'Small',
            'quality': 'Infinite'
        },
        'json': {
            'name': 'JSON (Configuration)',
            'description': 'Chart configuration for recreation',
            'extension': '.json',
            'mime_type': 'application/json',
            'icon': '⚙️',
            'size': 'Tiny',
            'quality': 'N/A'
        }
    }


def create_export_options_ui(
    fig: go.Figure,
    config: Dict,
    chart_name: str = "chart"
) -> Dict:
    """
    Create export options configuration.
    
    Args:
        fig: Plotly figure
        config: Chart configuration
        chart_name: Base name for exported files
        
    Returns:
        Dictionary with export data for each format
    """
    exports = {}
    
    # HTML export
    html_str = export_chart_html(fig, f"{chart_name}.html")
    exports['html'] = {
        'data': html_str,
        'filename': f"{chart_name}.html",
        'mime_type': 'text/html'
    }
    
    # JSON export
    json_str = export_chart_json(config)
    exports['json'] = {
        'data': json_str,
        'filename': f"{chart_name}_config.json",
        'mime_type': 'application/json'
    }
    
    # PNG and SVG require kaleido - handle gracefully
    try:
        # PNG export (4K)
        png_bytes = export_chart_png_high_res(fig)
        exports['png'] = {
            'data': png_bytes,
            'filename': f"{chart_name}_4K.png",
            'mime_type': 'image/png'
        }
        
        # SVG export
        svg_bytes = export_chart_svg(fig)
        exports['svg'] = {
            'data': svg_bytes,
            'filename': f"{chart_name}.svg",
            'mime_type': 'image/svg+xml'
        }
    except RuntimeError as e:
        # Kaleido not available
        exports['png'] = None
        exports['svg'] = None
        exports['error'] = str(e)
    
    return exports

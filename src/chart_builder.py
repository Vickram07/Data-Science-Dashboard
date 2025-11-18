"""Custom Chart Builder with interactive configuration."""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Optional, Any
import json
from src.chart_export import (
    export_chart_html,
    export_chart_json,
    export_chart_png_high_res,
    export_chart_svg,
    get_export_formats_info,
    create_export_options_ui
)


def create_chart_builder_ui(df: pd.DataFrame) -> None:
    """
    Create interactive chart builder interface.
    
    Args:
        df: Input dataframe
    """
    st.header("🎨 Custom Chart Builder")
    
    # Tab selection
    tab1, tab2, tab3 = st.tabs(["🔧 Build Custom", "📚 Use Template", "🌐 Community Templates"])
    
    with tab1:
        create_custom_chart_ui(df)
    
    with tab2:
        create_chart_templates_ui(df)
    
    with tab3:
        create_community_templates_ui(df)


def create_custom_chart_ui(df: pd.DataFrame) -> None:
    """
    Create custom chart builder interface.
    
    Args:
        df: Input dataframe
    """
    st.info("Build custom charts with drag-and-drop configuration and real-time preview")
    
    # Get column types
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    all_cols = df.columns.tolist()
    
    if len(all_cols) < 1:
        st.warning("No columns available in the dataset")
        return
    
    # Initialize session state for chart config
    if 'chart_config' not in st.session_state:
        st.session_state.chart_config = {
            'chart_type': 'scatter',
            'x_axis': None,
            'y_axis': None,
            'color': None,
            'size': None,
            'title': 'Custom Chart',
            'theme': 'plotly_white'
        }
    
    # Layout: Configuration on left, Preview on right
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### ⚙️ Chart Configuration")
        
        # Chart Type Selection
        st.markdown("#### 1️⃣ Chart Type")
        chart_type = st.selectbox(
            "Select Chart Type",
            key="builder_chart_type",
            [
                'scatter', 'line', 'bar', 'histogram', 'box', 
                'violin', 'heatmap', 'pie', 'area', 'funnel'
            ],
            index=['scatter', 'line', 'bar', 'histogram', 'box', 
                   'violin', 'heatmap', 'pie', 'area', 'funnel'].index(
                st.session_state.chart_config['chart_type']
            ),
            help="Choose the type of visualization"
        )
        st.session_state.chart_config['chart_type'] = chart_type
        
        st.markdown("---")
        
        # Data Mapping
        st.markdown("#### 2️⃣ Data Mapping")
        
        # X-axis
        if chart_type not in ['pie', 'funnel']:
            x_axis = st.selectbox(
                "X-Axis",
                ['None'] + all_cols,
                key="builder_x_axis",
                index=0 if st.session_state.chart_config['x_axis'] is None 
                      else all_cols.index(st.session_state.chart_config['x_axis']) + 1
                      if st.session_state.chart_config['x_axis'] in all_cols else 0,
                help="Select column for X-axis"
            )
            st.session_state.chart_config['x_axis'] = None if x_axis == 'None' else x_axis
        
        # Y-axis
        if chart_type not in ['histogram', 'pie', 'funnel']:
            y_axis = st.selectbox(
                "Y-Axis",
                ['None'] + all_cols,
                key="builder_y_axis",
                index=0 if st.session_state.chart_config['y_axis'] is None 
                      else all_cols.index(st.session_state.chart_config['y_axis']) + 1
                      if st.session_state.chart_config['y_axis'] in all_cols else 0,
                help="Select column for Y-axis"
            )
            st.session_state.chart_config['y_axis'] = None if y_axis == 'None' else y_axis
        
        # Color
        if chart_type not in ['heatmap']:
            color = st.selectbox(
                "Color By (optional)",
                ['None'] + all_cols,
                help="Color points/bars by this column"
            )
            st.session_state.chart_config['color'] = None if color == 'None' else color
        
        # Size (for scatter plots)
        if chart_type == 'scatter':
            size = st.selectbox(
                "Size By (optional)",
                ['None'] + numeric_cols,
                help="Size points by this column"
            )
            st.session_state.chart_config['size'] = None if size == 'None' else size
        
        st.markdown("---")
        
        # Styling
        st.markdown("#### 3️⃣ Styling")
        
        title = st.text_input(
            "Chart Title",
            value=st.session_state.chart_config['title']
        )
        st.session_state.chart_config['title'] = title
        
        theme = st.selectbox(
            "Theme",
            ['plotly_white', 'plotly_dark', 'seaborn', 'ggplot2', 'simple_white'],
            index=['plotly_white', 'plotly_dark', 'seaborn', 'ggplot2', 'simple_white'].index(
                st.session_state.chart_config['theme']
            )
        )
        st.session_state.chart_config['theme'] = theme
        
        # Color scale (for heatmaps and continuous colors)
        if chart_type in ['heatmap'] or (st.session_state.chart_config['color'] in numeric_cols):
            color_scale = st.selectbox(
                "Color Scale",
                ['Viridis', 'Plasma', 'Inferno', 'Magma', 'Cividis', 
                 'Blues', 'Reds', 'Greens', 'RdBu', 'Spectral']
            )
            st.session_state.chart_config['color_scale'] = color_scale
        
        st.markdown("---")
        
        # Action Buttons
        col_a, col_b = st.columns(2)
        
        with col_a:
            if st.button("🔄 Reset", use_container_width=True):
                st.session_state.chart_config = {
                    'chart_type': 'scatter',
                    'x_axis': None,
                    'y_axis': None,
                    'color': None,
                    'size': None,
                    'title': 'Custom Chart',
                    'theme': 'plotly_white'
                }
                st.rerun()
        
        with col_b:
            if st.button("💾 Save Config", use_container_width=True):
                st.session_state.saved_config = st.session_state.chart_config.copy()
                st.success("Configuration saved!")
    
    with col2:
        st.markdown("### 📊 Live Preview")
        
        # Generate chart based on configuration
        try:
            fig = generate_chart_from_config(df, st.session_state.chart_config)
            
            if fig:
                st.plotly_chart(fig, use_container_width=True)
                
                # Export options
                st.markdown("---")
                st.markdown("### 💾 Export Options")
                
                # Get export formats info
                formats_info = get_export_formats_info()
                
                # Create tabs for different export formats
                export_tabs = st.tabs(["📄 HTML", "🖼️ PNG", "📐 SVG", "⚙️ JSON"])
                
                with export_tabs[0]:
                    st.markdown("**HTML (Interactive)**")
                    st.caption("Fully interactive chart with zoom, pan, and hover capabilities")
                    
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        include_plotly = st.selectbox(
                            "Plotly.js Include Method",
                            ["cdn", "inline"],
                            help="CDN: smaller file, requires internet. Inline: larger file, works offline"
                        )
                    
                    html_str = export_chart_html(
                        fig, 
                        "custom_chart.html",
                        include_plotlyjs=include_plotly
                    )
                    
                    st.download_button(
                        "📥 Download HTML",
                        html_str,
                        "custom_chart.html",
                        "text/html",
                        use_container_width=True,
                        type="primary"
                    )
                    
                    st.info(f"💡 File size: ~{len(html_str) / 1024:.1f} KB")
                
                with export_tabs[1]:
                    st.markdown("**PNG (High Resolution)**")
                    st.caption("Static image perfect for presentations and documents")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        png_width = st.selectbox(
                            "Resolution",
                            [1920, 2560, 3840, 7680],
                            index=2,
                            format_func=lambda x: f"{x}px ({'HD' if x==1920 else '2K' if x==2560 else '4K' if x==3840 else '8K'})"
                        )
                    with col2:
                        png_scale = st.selectbox(
                            "Quality",
                            [1, 2, 3],
                            index=1,
                            format_func=lambda x: f"{x}x ({'Standard' if x==1 else 'High' if x==2 else 'Ultra'})"
                        )
                    
                    png_height = int(png_width * 9 / 16)  # 16:9 aspect ratio
                    
                    try:
                        if st.button("🎨 Generate PNG", use_container_width=True):
                            with st.spinner("Generating high-resolution PNG..."):
                                png_bytes = export_chart_png_high_res(
                                    fig,
                                    width=png_width,
                                    height=png_height,
                                    scale=png_scale
                                )
                                
                                st.download_button(
                                    "📥 Download PNG",
                                    png_bytes,
                                    f"custom_chart_{png_width}x{png_height}.png",
                                    "image/png",
                                    use_container_width=True,
                                    type="primary"
                                )
                                
                                st.success(f"✅ Generated {png_width}x{png_height} PNG at {png_scale}x quality")
                                st.info(f"💡 File size: ~{len(png_bytes) / 1024:.1f} KB")
                    except Exception as e:
                        st.error(f"❌ PNG export failed: {str(e)}")
                        st.info("💡 Install kaleido for image export: `pip install kaleido`")
                
                with export_tabs[2]:
                    st.markdown("**SVG (Vector Graphics)**")
                    st.caption("Scalable vector format perfect for print and publications")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        svg_width = st.number_input(
                            "Width (px)",
                            min_value=800,
                            max_value=10000,
                            value=1920,
                            step=100
                        )
                    with col2:
                        svg_height = st.number_input(
                            "Height (px)",
                            min_value=600,
                            max_value=10000,
                            value=1080,
                            step=100
                        )
                    
                    try:
                        if st.button("🎨 Generate SVG", use_container_width=True):
                            with st.spinner("Generating SVG..."):
                                svg_bytes = export_chart_svg(
                                    fig,
                                    width=svg_width,
                                    height=svg_height
                                )
                                
                                st.download_button(
                                    "📥 Download SVG",
                                    svg_bytes,
                                    "custom_chart.svg",
                                    "image/svg+xml",
                                    use_container_width=True,
                                    type="primary"
                                )
                                
                                st.success(f"✅ Generated {svg_width}x{svg_height} SVG")
                                st.info(f"💡 File size: ~{len(svg_bytes) / 1024:.1f} KB")
                    except Exception as e:
                        st.error(f"❌ SVG export failed: {str(e)}")
                        st.info("💡 Install kaleido for image export: `pip install kaleido`")
                
                with export_tabs[3]:
                    st.markdown("**JSON (Configuration)**")
                    st.caption("Chart configuration for recreation and sharing")
                    
                    config_json = export_chart_json(st.session_state.chart_config)
                    
                    st.code(config_json, language='json')
                    
                    st.download_button(
                        "📥 Download JSON",
                        config_json,
                        "chart_config.json",
                        "application/json",
                        use_container_width=True,
                        type="primary"
                    )
                    
                    st.info(f"💡 File size: {len(config_json)} bytes")
            
            else:
                st.info("👈 Configure your chart using the options on the left")
                st.markdown("""
                **Quick Start:**
                1. Select a chart type
                2. Choose columns for X and Y axes
                3. Optionally add color/size encoding
                4. Customize title and theme
                5. Export your chart!
                """)
        
        except Exception as e:
            st.error(f"Error generating chart: {str(e)}")
            st.info("Please check your configuration and try again")


def generate_chart_from_config(df: pd.DataFrame, config: Dict) -> Optional[go.Figure]:
    """
    Generate Plotly chart from configuration.
    
    Args:
        df: Input dataframe
        config: Chart configuration dictionary
        
    Returns:
        Plotly figure or None
    """
    chart_type = config.get('chart_type')
    x_axis = config.get('x_axis')
    y_axis = config.get('y_axis')
    color = config.get('color')
    size = config.get('size')
    title = config.get('title', 'Custom Chart')
    theme = config.get('theme', 'plotly_white')
    color_scale = config.get('color_scale', 'Viridis')
    
    fig = None
    
    try:
        # Scatter Plot
        if chart_type == 'scatter':
            if x_axis and y_axis:
                fig = px.scatter(
                    df, x=x_axis, y=y_axis,
                    color=color, size=size,
                    title=title,
                    template=theme,
                    color_continuous_scale=color_scale if color in df.select_dtypes(include=['number']).columns else None
                )
        
        # Line Chart
        elif chart_type == 'line':
            if x_axis and y_axis:
                fig = px.line(
                    df, x=x_axis, y=y_axis,
                    color=color,
                    title=title,
                    template=theme
                )
        
        # Bar Chart
        elif chart_type == 'bar':
            if x_axis and y_axis:
                fig = px.bar(
                    df, x=x_axis, y=y_axis,
                    color=color,
                    title=title,
                    template=theme,
                    color_continuous_scale=color_scale if color in df.select_dtypes(include=['number']).columns else None
                )
        
        # Histogram
        elif chart_type == 'histogram':
            if x_axis:
                fig = px.histogram(
                    df, x=x_axis,
                    color=color,
                    title=title,
                    template=theme
                )
        
        # Box Plot
        elif chart_type == 'box':
            if y_axis:
                fig = px.box(
                    df, x=x_axis, y=y_axis,
                    color=color,
                    title=title,
                    template=theme
                )
        
        # Violin Plot
        elif chart_type == 'violin':
            if y_axis:
                fig = px.violin(
                    df, x=x_axis, y=y_axis,
                    color=color,
                    title=title,
                    template=theme,
                    box=True
                )
        
        # Heatmap
        elif chart_type == 'heatmap':
            numeric_df = df.select_dtypes(include=['number'])
            if len(numeric_df.columns) >= 2:
                corr_matrix = numeric_df.corr()
                fig = px.imshow(
                    corr_matrix,
                    text_auto='.2f',
                    title=title,
                    template=theme,
                    color_continuous_scale=color_scale
                )
        
        # Pie Chart
        elif chart_type == 'pie':
            if x_axis:
                # Aggregate data for pie chart
                pie_data = df[x_axis].value_counts().reset_index()
                pie_data.columns = [x_axis, 'count']
                fig = px.pie(
                    pie_data,
                    names=x_axis,
                    values='count',
                    title=title,
                    template=theme
                )
        
        # Area Chart
        elif chart_type == 'area':
            if x_axis and y_axis:
                fig = px.area(
                    df, x=x_axis, y=y_axis,
                    color=color,
                    title=title,
                    template=theme
                )
        
        # Funnel Chart
        elif chart_type == 'funnel':
            if x_axis:
                # Aggregate data for funnel
                funnel_data = df[x_axis].value_counts().reset_index()
                funnel_data.columns = [x_axis, 'count']
                fig = px.funnel(
                    funnel_data,
                    x='count',
                    y=x_axis,
                    title=title,
                    template=theme
                )
        
        # Update layout
        if fig:
            fig.update_layout(
                hovermode='closest',
                height=600
            )
    
    except Exception as e:
        st.error(f"Error creating chart: {str(e)}")
        return None
    
    return fig



# Chart Templates
CHART_TEMPLATES = {
    'correlation_heatmap': {
        'name': '🔥 Correlation Heatmap',
        'description': 'Show correlations between all numeric variables',
        'config': {
            'chart_type': 'heatmap',
            'title': 'Correlation Heatmap',
            'theme': 'plotly_white',
            'color_scale': 'RdBu'
        },
        'requirements': ['numeric_cols >= 2']
    },
    'scatter_with_trend': {
        'name': '📈 Scatter with Trend',
        'description': 'Scatter plot with color encoding',
        'config': {
            'chart_type': 'scatter',
            'title': 'Scatter Plot Analysis',
            'theme': 'plotly_white',
            'color_scale': 'Viridis'
        },
        'requirements': ['numeric_cols >= 2']
    },
    'distribution_histogram': {
        'name': '📊 Distribution Analysis',
        'description': 'Histogram with color grouping',
        'config': {
            'chart_type': 'histogram',
            'title': 'Distribution Analysis',
            'theme': 'seaborn'
        },
        'requirements': ['numeric_cols >= 1']
    },
    'category_comparison': {
        'name': '📊 Category Comparison',
        'description': 'Bar chart comparing categories',
        'config': {
            'chart_type': 'bar',
            'title': 'Category Comparison',
            'theme': 'plotly_white'
        },
        'requirements': ['categorical_cols >= 1', 'numeric_cols >= 1']
    },
    'time_series': {
        'name': '⏰ Time Series',
        'description': 'Line chart for temporal data',
        'config': {
            'chart_type': 'line',
            'title': 'Time Series Analysis',
            'theme': 'plotly_white'
        },
        'requirements': ['numeric_cols >= 1']
    },
    'box_comparison': {
        'name': '📦 Box Plot Comparison',
        'description': 'Compare distributions across groups',
        'config': {
            'chart_type': 'box',
            'title': 'Distribution Comparison',
            'theme': 'plotly_white'
        },
        'requirements': ['numeric_cols >= 1']
    },
    'violin_analysis': {
        'name': '🎻 Violin Plot',
        'description': 'Detailed distribution with violin plots',
        'config': {
            'chart_type': 'violin',
            'title': 'Violin Plot Analysis',
            'theme': 'seaborn'
        },
        'requirements': ['numeric_cols >= 1']
    },
    'pie_breakdown': {
        'name': '🥧 Pie Chart',
        'description': 'Show proportions of categories',
        'config': {
            'chart_type': 'pie',
            'title': 'Category Breakdown',
            'theme': 'plotly_white'
        },
        'requirements': ['categorical_cols >= 1']
    },
    'area_trend': {
        'name': '📈 Area Chart',
        'description': 'Show trends with filled area',
        'config': {
            'chart_type': 'area',
            'title': 'Trend Analysis',
            'theme': 'plotly_white'
        },
        'requirements': ['numeric_cols >= 1']
    },
    'funnel_analysis': {
        'name': '🔻 Funnel Chart',
        'description': 'Show conversion or process flow',
        'config': {
            'chart_type': 'funnel',
            'title': 'Funnel Analysis',
            'theme': 'plotly_white'
        },
        'requirements': ['categorical_cols >= 1']
    }
}


def check_template_requirements(df: pd.DataFrame, requirements: List[str]) -> bool:
    """
    Check if dataframe meets template requirements.
    
    Args:
        df: Input dataframe
        requirements: List of requirement strings
        
    Returns:
        True if all requirements are met
    """
    numeric_cols = len(df.select_dtypes(include=['number']).columns)
    categorical_cols = len(df.select_dtypes(include=['object', 'category']).columns)
    
    for req in requirements:
        if 'numeric_cols' in req:
            threshold = int(req.split('>=')[1].strip())
            if numeric_cols < threshold:
                return False
        elif 'categorical_cols' in req:
            threshold = int(req.split('>=')[1].strip())
            if categorical_cols < threshold:
                return False
    
    return True


def create_chart_templates_ui(df: pd.DataFrame) -> None:
    """
    Create UI for chart templates.
    
    Args:
        df: Input dataframe
    """
    st.header("📚 Chart Templates")
    st.info("Quick-start templates for common chart types - just select columns and go!")
    
    # Get column types
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Template gallery
    st.markdown("### 🎨 Template Gallery")
    
    # Filter templates by availability
    available_templates = {
        key: template for key, template in CHART_TEMPLATES.items()
        if check_template_requirements(df, template['requirements'])
    }
    
    if not available_templates:
        st.warning("No templates available for this dataset. Try loading data with more columns.")
        return
    
    # Display templates in grid
    cols_per_row = 3
    template_keys = list(available_templates.keys())
    
    for i in range(0, len(template_keys), cols_per_row):
        cols = st.columns(cols_per_row)
        
        for j, col in enumerate(cols):
            if i + j < len(template_keys):
                template_key = template_keys[i + j]
                template = available_templates[template_key]
                
                with col:
                    with st.container():
                        st.markdown(f"**{template['name']}**")
                        st.caption(template['description'])
                        
                        if st.button(
                            "Use Template",
                            key=f"template_{template_key}",
                            use_container_width=True
                        ):
                            st.session_state.selected_template = template_key
                            st.session_state.template_config = template['config'].copy()
                            st.rerun()
    
    st.markdown("---")
    
    # Template configuration
    if 'selected_template' in st.session_state:
        template_key = st.session_state.selected_template
        template = CHART_TEMPLATES[template_key]
        
        st.markdown(f"### ⚙️ Configure: {template['name']}")
        
        config = st.session_state.template_config
        chart_type = config['chart_type']
        
        # Column selection based on chart type
        col1, col2 = st.columns(2)
        
        with col1:
            # X-axis
            if chart_type not in ['pie', 'funnel']:
                if chart_type == 'heatmap':
                    st.info("Heatmap will use all numeric columns automatically")
                else:
                    x_axis = st.selectbox(
                        "X-Axis Column",
                        df.columns.tolist(),
                        help="Select column for X-axis"
                    )
                    config['x_axis'] = x_axis
        
        with col2:
            # Y-axis
            if chart_type not in ['histogram', 'pie', 'funnel', 'heatmap']:
                y_axis = st.selectbox(
                    "Y-Axis Column",
                    df.columns.tolist(),
                    help="Select column for Y-axis"
                )
                config['y_axis'] = y_axis
        
        # Optional: Color
        if chart_type not in ['heatmap']:
            color = st.selectbox(
                "Color By (optional)",
                ['None'] + df.columns.tolist(),
                help="Group by color"
            )
            config['color'] = None if color == 'None' else color
        
        # Optional: Size (for scatter)
        if chart_type == 'scatter' and numeric_cols:
            size = st.selectbox(
                "Size By (optional)",
                ['None'] + numeric_cols,
                key="template_size_selector",
                help="Size points by this column"
            )
            config['size'] = None if size == 'None' else size
        
        # Title customization
        title = st.text_input(
            "Chart Title",
            value=config['title']
        )
        config['title'] = title
        
        st.markdown("---")
        
        # Generate chart
        col_gen1, col_gen2 = st.columns([3, 1])
        
        with col_gen1:
            if st.button("🎨 Generate Chart", type="primary", use_container_width=True):
                st.session_state.show_template_chart = True
                st.rerun()
        
        with col_gen2:
            if st.button("🔄 Reset", use_container_width=True):
                if 'selected_template' in st.session_state:
                    del st.session_state.selected_template
                if 'template_config' in st.session_state:
                    del st.session_state.template_config
                if 'show_template_chart' in st.session_state:
                    del st.session_state.show_template_chart
                st.rerun()
        
        # Display chart
        if st.session_state.get('show_template_chart', False):
            st.markdown("---")
            st.markdown("### 📊 Your Chart")
            
            try:
                fig = generate_chart_from_config(df, config)
                
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Export options
                    st.markdown("### 💾 Export")
                    
                    col_exp1, col_exp2, col_exp3 = st.columns(3)
                    
                    with col_exp1:
                        html_str = fig.to_html()
                        st.download_button(
                            "📄 HTML",
                            html_str,
                            f"{template_key}.html",
                            "text/html",
                            use_container_width=True
                        )
                    
                    with col_exp2:
                        config_json = json.dumps(config, indent=2)
                        st.download_button(
                            "⚙️ Config",
                            config_json,
                            f"{template_key}_config.json",
                            "application/json",
                            use_container_width=True
                        )
                    
                    with col_exp3:
                        st.info("📸 PNG via chart menu")
                    
                    # Save as custom template
                    st.markdown("---")
                    
                    with st.expander("💾 Save as Custom Template"):
                        custom_name = st.text_input(
                            "Template Name",
                            value=f"My {template['name']}"
                        )
                        
                        if st.button("Save Template"):
                            if 'custom_templates' not in st.session_state:
                                st.session_state.custom_templates = {}
                            
                            st.session_state.custom_templates[custom_name] = config.copy()
                            st.success(f"✅ Saved as '{custom_name}'!")
                
                else:
                    st.error("Could not generate chart. Please check your configuration.")
            
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    # Custom templates section
    if 'custom_templates' in st.session_state and st.session_state.custom_templates:
        st.markdown("---")
        st.markdown("### 💾 My Custom Templates")
        
        # Export all templates button
        col_exp_all1, col_exp_all2 = st.columns([3, 1])
        with col_exp_all1:
            st.caption(f"{len(st.session_state.custom_templates)} custom template(s)")
        with col_exp_all2:
            templates_json = json.dumps(st.session_state.custom_templates, indent=2)
            st.download_button(
                "📤 Export All",
                templates_json,
                "my_chart_templates.json",
                "application/json",
                use_container_width=True,
                help="Download all your custom templates to share with others"
            )
        
        st.markdown("")
        
        for name, config in st.session_state.custom_templates.items():
            col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
            
            with col1:
                st.write(f"**{name}**")
            
            with col2:
                if st.button("Load", key=f"load_{name}", use_container_width=True):
                    st.session_state.selected_template = name
                    st.session_state.template_config = config.copy()
                    st.session_state.show_template_chart = True
                    st.rerun()
            
            with col3:
                # Export single template
                template_json = json.dumps({name: config}, indent=2)
                st.download_button(
                    "📤",
                    template_json,
                    f"{name.replace(' ', '_')}.json",
                    "application/json",
                    key=f"export_{name}",
                    use_container_width=True,
                    help="Export this template"
                )
            
            with col4:
                if st.button("🗑️", key=f"delete_{name}", use_container_width=True, help="Delete template"):
                    del st.session_state.custom_templates[name]
                    st.rerun()
    
    # Import templates section
    st.markdown("---")
    st.markdown("### 📥 Import Templates")
    
    with st.expander("Import templates from file"):
        st.info("Import chart templates shared by others or from your previous exports")
        
        uploaded_file = st.file_uploader(
            "Choose a template file",
            type=['json'],
            help="Upload a JSON file containing chart templates",
            key="template_uploader"
        )
        
        if uploaded_file is not None:
            try:
                # Read and parse JSON
                templates_data = json.loads(uploaded_file.read().decode('utf-8'))
                
                # Validate structure
                if not isinstance(templates_data, dict):
                    st.error("Invalid template file format. Expected a JSON object.")
                else:
                    # Show preview
                    st.success(f"✅ Found {len(templates_data)} template(s)")
                    
                    # Display templates to import
                    st.markdown("**Templates in file:**")
                    for template_name in templates_data.keys():
                        st.write(f"- {template_name}")
                    
                    col_imp1, col_imp2 = st.columns(2)
                    
                    with col_imp1:
                        if st.button("✅ Import All", type="primary", use_container_width=True):
                            if 'custom_templates' not in st.session_state:
                                st.session_state.custom_templates = {}
                            
                            # Merge templates (with conflict handling)
                            conflicts = []
                            imported = 0
                            
                            for name, config in templates_data.items():
                                if name in st.session_state.custom_templates:
                                    # Add suffix to avoid overwriting
                                    new_name = f"{name} (imported)"
                                    st.session_state.custom_templates[new_name] = config
                                    conflicts.append(name)
                                else:
                                    st.session_state.custom_templates[name] = config
                                imported += 1
                            
                            st.success(f"✅ Imported {imported} template(s)!")
                            
                            if conflicts:
                                st.info(f"ℹ️ Renamed {len(conflicts)} template(s) to avoid conflicts: {', '.join(conflicts)}")
                            
                            st.rerun()
                    
                    with col_imp2:
                        if st.button("❌ Cancel", use_container_width=True):
                            st.rerun()
            
            except json.JSONDecodeError:
                st.error("❌ Invalid JSON file. Please upload a valid template file.")
            except Exception as e:
                st.error(f"❌ Error importing templates: {str(e)}")


def create_community_templates_ui(df: pd.DataFrame) -> None:
    """
    Create UI for community-shared templates.
    
    Args:
        df: Input dataframe
    """
    st.header("🌐 Community Templates")
    st.info("Pre-made professional templates ready to use with your data")
    
    # Load community templates
    try:
        import os
        template_file = os.path.join(os.path.dirname(__file__), 'chart_templates_library.json')
        
        if os.path.exists(template_file):
            with open(template_file, 'r') as f:
                community_templates = json.load(f)
        else:
            st.warning("Community templates file not found.")
            return
    except Exception as e:
        st.error(f"Error loading community templates: {str(e)}")
        return
    
    # Get column types
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    all_cols = df.columns.tolist()
    
    # Display templates in grid
    st.markdown("### 🎨 Available Templates")
    
    cols_per_row = 2
    template_items = list(community_templates.items())
    
    for i in range(0, len(template_items), cols_per_row):
        cols = st.columns(cols_per_row)
        
        for j, col in enumerate(cols):
            if i + j < len(template_items):
                template_name, template_config = template_items[i + j]
                
                with col:
                    with st.container():
                        st.markdown(f"#### {template_name}")
                        
                        # Show template details
                        chart_type = template_config.get('chart_type', 'Unknown')
                        theme = template_config.get('theme', 'plotly_white')
                        
                        st.caption(f"📊 Type: {chart_type.title()} | 🎨 Theme: {theme}")
                        
                        col_btn1, col_btn2 = st.columns(2)
                        
                        with col_btn1:
                            if st.button(
                                "Use Template",
                                key=f"community_{template_name}",
                                use_container_width=True,
                                type="primary"
                            ):
                                st.session_state.selected_community_template = template_name
                                st.session_state.community_template_config = template_config.copy()
                                st.rerun()
                        
                        with col_btn2:
                            # Add to my templates
                            if st.button(
                                "💾 Save",
                                key=f"save_community_{template_name}",
                                use_container_width=True,
                                help="Add to My Templates"
                            ):
                                if 'custom_templates' not in st.session_state:
                                    st.session_state.custom_templates = {}
                                
                                # Check for duplicates
                                save_name = template_name
                                counter = 1
                                while save_name in st.session_state.custom_templates:
                                    save_name = f"{template_name} ({counter})"
                                    counter += 1
                                
                                st.session_state.custom_templates[save_name] = template_config.copy()
                                st.success(f"✅ Saved as '{save_name}'!")
                                st.rerun()
                        
                        st.markdown("---")
    
    # Configure selected template
    if 'selected_community_template' in st.session_state:
        st.markdown("---")
        template_name = st.session_state.selected_community_template
        config = st.session_state.community_template_config
        
        st.markdown(f"### ⚙️ Configure: {template_name}")
        
        chart_type = config['chart_type']
        
        # Column selection based on chart type
        col1, col2 = st.columns(2)
        
        with col1:
            # X-axis
            if chart_type not in ['pie', 'funnel', 'heatmap']:
                x_axis = st.selectbox(
                    "X-Axis Column",
                    all_cols,
                    help="Select column for X-axis",
                    key="community_x"
                )
                config['x_axis'] = x_axis
        
        with col2:
            # Y-axis
            if chart_type not in ['histogram', 'pie', 'funnel', 'heatmap']:
                y_axis = st.selectbox(
                    "Y-Axis Column",
                    all_cols,
                    help="Select column for Y-axis",
                    key="community_y"
                )
                config['y_axis'] = y_axis
        
        # Optional: Color
        if chart_type not in ['heatmap']:
            color = st.selectbox(
                "Color By (optional)",
                ['None'] + all_cols,
                help="Group by color",
                key="community_color"
            )
            config['color'] = None if color == 'None' else color
        
        # Optional: Size (for scatter)
        if chart_type == 'scatter' and numeric_cols:
            size = st.selectbox(
                "Size By (optional)",
                ['None'] + numeric_cols,
                help="Size points by this column",
                key="community_size"
            )
            config['size'] = None if size == 'None' else size
        
        # Title customization
        title = st.text_input(
            "Chart Title",
            value=config['title'],
            key="community_title"
        )
        config['title'] = title
        
        st.markdown("---")
        
        # Generate chart
        col_gen1, col_gen2 = st.columns([3, 1])
        
        with col_gen1:
            if st.button("🎨 Generate Chart", type="primary", use_container_width=True, key="community_generate"):
                st.session_state.show_community_chart = True
                st.rerun()
        
        with col_gen2:
            if st.button("🔄 Reset", use_container_width=True, key="community_reset"):
                if 'selected_community_template' in st.session_state:
                    del st.session_state.selected_community_template
                if 'community_template_config' in st.session_state:
                    del st.session_state.community_template_config
                if 'show_community_chart' in st.session_state:
                    del st.session_state.show_community_chart
                st.rerun()
        
        # Display chart
        if st.session_state.get('show_community_chart', False):
            st.markdown("---")
            st.markdown("### 📊 Your Chart")
            
            try:
                fig = generate_chart_from_config(df, config)
                
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Export options
                    st.markdown("### 💾 Export")
                    
                    col_exp1, col_exp2, col_exp3 = st.columns(3)
                    
                    with col_exp1:
                        html_str = fig.to_html()
                        st.download_button(
                            "📄 HTML",
                            html_str,
                            f"{template_name.replace(' ', '_')}.html",
                            "text/html",
                            use_container_width=True
                        )
                    
                    with col_exp2:
                        config_json = json.dumps(config, indent=2)
                        st.download_button(
                            "⚙️ Config",
                            config_json,
                            f"{template_name.replace(' ', '_')}_config.json",
                            "application/json",
                            use_container_width=True
                        )
                    
                    with col_exp3:
                        st.info("📸 PNG via chart menu")
                
                else:
                    st.error("Could not generate chart. Please check your configuration.")
            
            except Exception as e:
                st.error(f"Error: {str(e)}")

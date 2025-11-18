"""Interactive EDA Dashboard with multi-chart layouts and linked brushing."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from src.viz import (
    create_histogram,
    create_boxplot,
    create_scatter,
    create_line_chart,
    create_bar_chart,
    create_correlation_heatmap,
)


class MultiChartLayout:
    """Manages multi-chart grid layouts for EDA."""
    
    LAYOUT_CONFIGS = {
        "1x1": {"rows": 1, "cols": 1, "name": "Single Chart"},
        "1x2": {"rows": 1, "cols": 2, "name": "2 Charts (Horizontal)"},
        "2x1": {"rows": 2, "cols": 1, "name": "2 Charts (Vertical)"},
        "2x2": {"rows": 2, "cols": 2, "name": "4 Charts (Grid)"},
        "3x3": {"rows": 3, "cols": 3, "name": "9 Charts (Large Grid)"},
    }
    
    def __init__(self, layout_type: str = "2x2"):
        """
        Initialize multi-chart layout.
        
        Args:
            layout_type: Layout configuration key (e.g., "2x2", "3x3")
        """
        self.layout_type = layout_type
        self.config = self.LAYOUT_CONFIGS.get(layout_type, self.LAYOUT_CONFIGS["2x2"])
        self.rows = self.config["rows"]
        self.cols = self.config["cols"]
        self.total_charts = self.rows * self.cols
    
    def render_grid(self, charts: List[go.Figure], chart_height: int = 400) -> None:
        """
        Render charts in a grid layout.
        
        Args:
            charts: List of Plotly figures to display
            chart_height: Height of each chart in pixels
        """
        if not charts:
            st.warning("No charts to display")
            return
        
        # Ensure we have enough charts
        num_charts = min(len(charts), self.total_charts)
        
        # Create grid
        for row_idx in range(self.rows):
            cols = st.columns(self.cols)
            
            for col_idx in range(self.cols):
                chart_idx = row_idx * self.cols + col_idx
                
                if chart_idx < num_charts:
                    with cols[col_idx]:
                        # Update chart height
                        charts[chart_idx].update_layout(height=chart_height)
                        st.plotly_chart(
                            charts[chart_idx],
                            use_container_width=True,
                            key=f"chart_{row_idx}_{col_idx}"
                        )
                else:
                    # Empty placeholder
                    with cols[col_idx]:
                        st.empty()


def create_eda_dashboard_ui(df: pd.DataFrame) -> None:
    """
    Create interactive EDA dashboard with multi-chart layout.
    
    Args:
        df: Input dataframe
    """
    st.header("📊 Interactive EDA Dashboard")
    
    # Layout controls
    st.subheader("Layout Configuration")
    
    col1, col2, col3 = st.columns([2, 2, 1])
    
    with col1:
        layout_options = {k: v["name"] for k, v in MultiChartLayout.LAYOUT_CONFIGS.items()}
        selected_layout = st.selectbox(
            "Select Layout",
            options=list(layout_options.keys()),
            format_func=lambda x: layout_options[x],
            index=3  # Default to 2x2
        )
    
    with col2:
        chart_height = st.slider(
            "Chart Height (px)",
            min_value=200,
            max_value=800,
            value=400,
            step=50,
            help="Adjust the height of each chart"
        )
    
    with col3:
        responsive_mode = st.checkbox(
            "Responsive",
            value=True,
            help="Auto-adjust chart sizes"
        )
    
    st.markdown("---")
    
    # Initialize layout
    layout = MultiChartLayout(selected_layout)
    
    # Get column types
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Chart selection
    st.subheader("Select Charts to Display")
    
    max_charts = layout.total_charts
    
    # Create chart configuration
    charts_to_display = []
    chart_configs = []
    
    # Use expander for chart selection
    with st.expander("📈 Configure Charts", expanded=True):
        for i in range(max_charts):
            st.markdown(f"**Chart {i+1}**")
            
            col_a, col_b, col_c = st.columns([1, 1, 1])
            
            with col_a:
                chart_type = st.selectbox(
                    "Type",
                    options=["None", "Histogram", "Boxplot", "Scatter", "Bar", "Correlation"],
                    key=f"chart_type_{i}"
                )
            
            config = {"type": chart_type}
            
            if chart_type != "None":
                with col_b:
                    if chart_type == "Histogram":
                        if numeric_cols:
                            config["column"] = st.selectbox(
                                "Column",
                                options=numeric_cols,
                                key=f"chart_col_{i}"
                            )
                    
                    elif chart_type == "Boxplot":
                        if numeric_cols:
                            config["column"] = st.selectbox(
                                "Column",
                                options=numeric_cols,
                                key=f"chart_col_{i}"
                            )
                    
                    elif chart_type == "Scatter":
                        if len(numeric_cols) >= 2:
                            config["x"] = st.selectbox(
                                "X-axis",
                                options=numeric_cols,
                                key=f"chart_x_{i}"
                            )
                    
                    elif chart_type == "Bar":
                        if categorical_cols and numeric_cols:
                            config["x"] = st.selectbox(
                                "Category",
                                options=categorical_cols,
                                key=f"chart_x_{i}"
                            )
                    
                    elif chart_type == "Correlation":
                        config["columns"] = None  # Use all numeric columns
                
                with col_c:
                    if chart_type == "Scatter" and len(numeric_cols) >= 2:
                        remaining_cols = [c for c in numeric_cols if c != config.get("x")]
                        if remaining_cols:
                            config["y"] = st.selectbox(
                                "Y-axis",
                                options=remaining_cols,
                                key=f"chart_y_{i}"
                            )
                    
                    elif chart_type == "Bar" and numeric_cols:
                        config["y"] = st.selectbox(
                            "Value",
                            options=numeric_cols,
                            key=f"chart_y_{i}"
                        )
            
            chart_configs.append(config)
            
            if i < max_charts - 1:
                st.markdown("---")
    
    # Generate charts button
    if st.button("🎨 Generate Dashboard", type="primary"):
        with st.spinner("Creating charts..."):
            for config in chart_configs:
                chart_type = config.get("type")
                
                try:
                    if chart_type == "Histogram" and "column" in config:
                        fig = create_histogram(df, config["column"])
                        charts_to_display.append(fig)
                    
                    elif chart_type == "Boxplot" and "column" in config:
                        fig = create_boxplot(df, config["column"])
                        charts_to_display.append(fig)
                    
                    elif chart_type == "Scatter" and "x" in config and "y" in config:
                        fig = create_scatter(df, config["x"], config["y"])
                        charts_to_display.append(fig)
                    
                    elif chart_type == "Bar" and "x" in config and "y" in config:
                        # Aggregate data for bar chart
                        agg_df = df.groupby(config["x"])[config["y"]].mean().reset_index()
                        fig = create_bar_chart(agg_df, config["x"], config["y"])
                        charts_to_display.append(fig)
                    
                    elif chart_type == "Correlation":
                        fig = create_correlation_heatmap(df)
                        charts_to_display.append(fig)
                
                except Exception as e:
                    st.error(f"Error creating {chart_type} chart: {str(e)}")
            
            # Display charts in grid
            if charts_to_display:
                st.markdown("---")
                st.subheader("Dashboard View")
                layout.render_grid(charts_to_display, chart_height)
                
                st.success(f"✅ Generated {len(charts_to_display)} charts in {layout.config['name']} layout")
            else:
                st.warning("No charts were generated. Please configure at least one chart.")


def create_quick_eda_dashboard(df: pd.DataFrame) -> None:
    """
    Create a quick EDA dashboard with automatic chart selection.
    
    Args:
        df: Input dataframe
    """
    st.header("⚡ Quick EDA Dashboard")
    st.info("Automatically generated charts based on your data")
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    charts = []
    
    # Auto-generate relevant charts
    if len(numeric_cols) >= 1:
        # Histogram of first numeric column
        charts.append(create_histogram(df, numeric_cols[0]))
    
    if len(numeric_cols) >= 2:
        # Scatter plot of first two numeric columns
        charts.append(create_scatter(df, numeric_cols[0], numeric_cols[1]))
    
    if len(numeric_cols) >= 1:
        # Boxplot of first numeric column
        charts.append(create_boxplot(df, numeric_cols[0]))
    
    if len(numeric_cols) >= 2:
        # Correlation heatmap
        charts.append(create_correlation_heatmap(df))
    
    # Display in 2x2 grid
    if charts:
        layout = MultiChartLayout("2x2")
        layout.render_grid(charts, chart_height=400)
        
        st.success(f"✅ Generated {len(charts)} automatic charts")
    else:
        st.warning("Not enough numeric data to generate automatic charts")



class LinkedBrushingDashboard:
    """Dashboard with linked brushing - selection in one chart filters others."""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize linked brushing dashboard.
        
        Args:
            df: Input dataframe
        """
        self.df = df
        self.filtered_df = df.copy()
        
        # Initialize session state for selections
        if 'brush_selection' not in st.session_state:
            st.session_state.brush_selection = None
        if 'selected_indices' not in st.session_state:
            st.session_state.selected_indices = None
    
    def create_linked_scatter(
        self, 
        x: str, 
        y: str, 
        color: Optional[str] = None,
        title: Optional[str] = None,
        highlight_indices: Optional[List[int]] = None
    ) -> go.Figure:
        """
        Create scatter plot with linked brushing support.
        
        Args:
            x: X-axis column
            y: Y-axis column
            color: Optional color column
            title: Chart title
            highlight_indices: Indices to highlight
            
        Returns:
            Plotly figure with selection support
        """
        df_to_plot = self.filtered_df if highlight_indices is None else self.df
        
        # Create base scatter plot
        fig = px.scatter(
            df_to_plot,
            x=x,
            y=y,
            color=color,
            title=title or f"{y} vs {x}",
            template="plotly_white",
            hover_data=df_to_plot.columns
        )
        
        # Highlight selected points if any
        if highlight_indices is not None and len(highlight_indices) > 0:
            # Dim non-selected points
            fig.update_traces(
                marker=dict(opacity=0.3, size=6),
                selector=dict(mode='markers')
            )
            
            # Highlight selected points
            selected_df = self.df.iloc[highlight_indices]
            fig.add_trace(
                go.Scatter(
                    x=selected_df[x],
                    y=selected_df[y],
                    mode='markers',
                    marker=dict(
                        size=10,
                        color='red',
                        opacity=0.8,
                        line=dict(width=2, color='darkred')
                    ),
                    name='Selected',
                    showlegend=True
                )
            )
        
        # Enable selection
        fig.update_layout(
            dragmode='select',
            selectdirection='any',
            hovermode='closest'
        )
        
        return fig
    
    def create_linked_histogram(
        self,
        column: str,
        bins: int = 30,
        title: Optional[str] = None,
        highlight_indices: Optional[List[int]] = None
    ) -> go.Figure:
        """
        Create histogram with linked brushing support.
        
        Args:
            column: Column for histogram
            bins: Number of bins
            title: Chart title
            highlight_indices: Indices to highlight
            
        Returns:
            Plotly figure
        """
        # Create histogram of all data
        fig = go.Figure()
        
        # Add full data histogram (dimmed if selection exists)
        opacity = 0.3 if highlight_indices is not None and len(highlight_indices) > 0 else 0.7
        fig.add_trace(
            go.Histogram(
                x=self.df[column],
                nbinsx=bins,
                name='All Data',
                marker=dict(
                    color='lightblue',
                    opacity=opacity,
                    line=dict(width=1, color='white')
                )
            )
        )
        
        # Add selected data histogram if selection exists
        if highlight_indices is not None and len(highlight_indices) > 0:
            selected_df = self.df.iloc[highlight_indices]
            fig.add_trace(
                go.Histogram(
                    x=selected_df[column],
                    nbinsx=bins,
                    name='Selected',
                    marker=dict(
                        color='red',
                        opacity=0.7,
                        line=dict(width=1, color='darkred')
                    )
                )
            )
        
        fig.update_layout(
            title=title or f"Distribution of {column}",
            xaxis_title=column,
            yaxis_title="Count",
            template="plotly_white",
            barmode='overlay',
            hovermode='x unified'
        )
        
        return fig
    
    def create_linked_boxplot(
        self,
        column: str,
        group_by: Optional[str] = None,
        title: Optional[str] = None,
        highlight_indices: Optional[List[int]] = None
    ) -> go.Figure:
        """
        Create boxplot with linked brushing support.
        
        Args:
            column: Column for boxplot
            group_by: Optional grouping column
            title: Chart title
            highlight_indices: Indices to highlight
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        if group_by:
            # Grouped boxplot
            for group in self.df[group_by].unique():
                group_data = self.df[self.df[group_by] == group][column]
                
                opacity = 0.3 if highlight_indices is not None and len(highlight_indices) > 0 else 0.7
                fig.add_trace(
                    go.Box(
                        y=group_data,
                        name=str(group),
                        marker=dict(opacity=opacity)
                    )
                )
            
            # Add selected data if exists
            if highlight_indices is not None and len(highlight_indices) > 0:
                selected_df = self.df.iloc[highlight_indices]
                for group in selected_df[group_by].unique():
                    group_data = selected_df[selected_df[group_by] == group][column]
                    fig.add_trace(
                        go.Box(
                            y=group_data,
                            name=f"{group} (Selected)",
                            marker=dict(color='red', opacity=0.7)
                        )
                    )
        else:
            # Single boxplot
            opacity = 0.3 if highlight_indices is not None and len(highlight_indices) > 0 else 0.7
            fig.add_trace(
                go.Box(
                    y=self.df[column],
                    name='All Data',
                    marker=dict(opacity=opacity)
                )
            )
            
            if highlight_indices is not None and len(highlight_indices) > 0:
                selected_df = self.df.iloc[highlight_indices]
                fig.add_trace(
                    go.Box(
                        y=selected_df[column],
                        name='Selected',
                        marker=dict(color='red', opacity=0.7)
                    )
                )
        
        fig.update_layout(
            title=title or f"Boxplot of {column}",
            yaxis_title=column,
            template="plotly_white",
            hovermode='closest'
        )
        
        return fig


def create_linked_brushing_dashboard(df: pd.DataFrame) -> None:
    """
    Create interactive dashboard with linked brushing.
    
    Args:
        df: Input dataframe
    """
    st.header("🔗 Linked Brushing Dashboard")
    st.info("💡 Select points in scatter plots to filter all other charts. Click 'Reset Selection' to clear.")
    
    # Initialize dashboard
    dashboard = LinkedBrushingDashboard(df)
    
    # Get column types
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    if len(numeric_cols) < 2:
        st.warning("⚠️ Need at least 2 numeric columns for linked brushing")
        return
    
    # Selection controls
    col1, col2, col3 = st.columns([2, 2, 1])
    
    with col1:
        x_col = st.selectbox("X-axis (for selection)", numeric_cols, key="brush_x")
    
    with col2:
        y_cols = [c for c in numeric_cols if c != x_col]
        y_col = st.selectbox("Y-axis (for selection)", y_cols, key="brush_y")
    
    with col3:
        if st.button("🔄 Reset Selection", use_container_width=True):
            st.session_state.selected_indices = None
            st.session_state.brush_selection = None
            st.rerun()
    
    st.markdown("---")
    
    # Manual selection input (simulating brush selection)
    st.subheader("📍 Selection Controls")
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        # Range selection for X
        x_min, x_max = float(df[x_col].min()), float(df[x_col].max())
        x_range = st.slider(
            f"Select {x_col} range",
            x_min, x_max, (x_min, x_max),
            key="x_range_slider"
        )
    
    with col_b:
        # Range selection for Y
        y_min, y_max = float(df[y_col].min()), float(df[y_col].max())
        y_range = st.slider(
            f"Select {y_col} range",
            y_min, y_max, (y_min, y_max),
            key="y_range_slider"
        )
    
    # Apply selection
    if st.button("✅ Apply Selection", type="primary"):
        # Find indices within selected ranges
        mask = (
            (df[x_col] >= x_range[0]) & (df[x_col] <= x_range[1]) &
            (df[y_col] >= y_range[0]) & (df[y_col] <= y_range[1])
        )
        selected_indices = df[mask].index.tolist()
        st.session_state.selected_indices = selected_indices
        
        if len(selected_indices) > 0:
            st.success(f"✅ Selected {len(selected_indices)} points out of {len(df)}")
        else:
            st.warning("⚠️ No points in selected range")
    
    # Get current selection
    selected_indices = st.session_state.selected_indices
    
    # Display selection info
    if selected_indices and len(selected_indices) > 0:
        st.info(f"📊 Currently showing {len(selected_indices)} selected points out of {len(df)} total")
    
    st.markdown("---")
    
    # Create linked charts
    st.subheader("📊 Linked Charts")
    
    # Main scatter plot (selection source)
    st.markdown("**Selection Chart** (adjust sliders above to select points)")
    fig_main = dashboard.create_linked_scatter(
        x_col, y_col,
        title=f"Main Selection: {y_col} vs {x_col}",
        highlight_indices=selected_indices
    )
    st.plotly_chart(fig_main, use_container_width=True)
    
    st.markdown("---")
    
    # Linked charts in 2x2 grid
    st.markdown("**Linked Views** (automatically filtered by selection)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Histogram of X
        fig_hist_x = dashboard.create_linked_histogram(
            x_col,
            title=f"Distribution of {x_col}",
            highlight_indices=selected_indices
        )
        st.plotly_chart(fig_hist_x, use_container_width=True)
        
        # Boxplot of X
        if len(numeric_cols) >= 1:
            fig_box_x = dashboard.create_linked_boxplot(
                x_col,
                title=f"Boxplot of {x_col}",
                highlight_indices=selected_indices
            )
            st.plotly_chart(fig_box_x, use_container_width=True)
    
    with col2:
        # Histogram of Y
        fig_hist_y = dashboard.create_linked_histogram(
            y_col,
            title=f"Distribution of {y_col}",
            highlight_indices=selected_indices
        )
        st.plotly_chart(fig_hist_y, use_container_width=True)
        
        # Boxplot of Y
        fig_box_y = dashboard.create_linked_boxplot(
            y_col,
            title=f"Boxplot of {y_col}",
            highlight_indices=selected_indices
        )
        st.plotly_chart(fig_box_y, use_container_width=True)
    
    # Additional scatter plot if more columns available
    if len(numeric_cols) >= 3:
        st.markdown("---")
        st.markdown("**Additional Linked View**")
        
        other_cols = [c for c in numeric_cols if c not in [x_col, y_col]]
        if other_cols:
            fig_extra = dashboard.create_linked_scatter(
                other_cols[0], 
                numeric_cols[0] if numeric_cols[0] != other_cols[0] else numeric_cols[1],
                title=f"Additional View",
                highlight_indices=selected_indices
            )
            st.plotly_chart(fig_extra, use_container_width=True)
    
    # Show selected data table
    if selected_indices and len(selected_indices) > 0:
        st.markdown("---")
        st.subheader("📋 Selected Data")
        
        with st.expander("View Selected Rows", expanded=False):
            selected_df = df.iloc[selected_indices]
            st.dataframe(selected_df, use_container_width=True)
            
            # Download selected data
            csv = selected_df.to_csv(index=False)
            st.download_button(
                "📥 Download Selected Data (CSV)",
                csv,
                "selected_data.csv",
                "text/csv",
                use_container_width=True
            )



def create_recommended_dashboard(df: pd.DataFrame) -> None:
    """
    Create dashboard with automatic chart recommendations.
    
    Args:
        df: Input dataframe
    """
    from src.chart_recommender import ChartRecommender, get_chart_icon
    
    st.header("🎯 Smart Chart Recommendations")
    st.info("💡 AI-powered chart suggestions based on your data characteristics")
    
    # Initialize recommender
    recommender = ChartRecommender(df)
    
    # Show data summary
    with st.expander("📊 Data Summary", expanded=True):
        summary = recommender.get_data_summary()
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Rows", f"{summary['total_rows']:,}")
        with col2:
            st.metric("Numeric Cols", summary['numeric_columns'])
        with col3:
            st.metric("Categorical Cols", summary['categorical_columns'])
        with col4:
            st.metric("Missing %", f"{summary['missing_pct']:.1f}%")
    
    st.markdown("---")
    
    # Get recommendations
    with st.spinner("🔍 Analyzing your data..."):
        recommendations = recommender.recommend_charts(max_recommendations=10)
    
    if not recommendations:
        st.warning("⚠️ Not enough data to generate recommendations. Try loading a dataset with more columns.")
        return
    
    st.success(f"✅ Generated {len(recommendations)} chart recommendations!")
    
    # Recommendation selection
    st.subheader("📋 Recommended Charts")
    
    # Group by priority
    high_priority = [r for r in recommendations if r.priority == 1]
    medium_priority = [r for r in recommendations if r.priority == 2]
    low_priority = [r for r in recommendations if r.priority >= 3]
    
    # Display recommendations by priority
    if high_priority:
        st.markdown("### ⭐ High Priority (Must See)")
        for i, rec in enumerate(high_priority):
            with st.expander(f"{get_chart_icon(rec.chart_type)} {rec.title}", expanded=True):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown(f"**Description:** {rec.description}")
                    st.markdown(f"**Reason:** {rec.reason}")
                    st.markdown(f"**Columns:** {', '.join(rec.columns)}")
                
                with col2:
                    if st.button(f"📊 Generate", key=f"high_{i}", use_container_width=True):
                        st.session_state[f'show_chart_high_{i}'] = True
                
                # Show chart if button clicked
                if st.session_state.get(f'show_chart_high_{i}', False):
                    with st.spinner("Creating chart..."):
                        fig = _create_chart_from_recommendation(df, rec)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Explanation
                            explanation = recommender.explain_recommendation(rec)
                            st.info(f"💡 **Insight:** {explanation}")
    
    if medium_priority:
        st.markdown("### 📊 Medium Priority (Recommended)")
        for i, rec in enumerate(medium_priority):
            with st.expander(f"{get_chart_icon(rec.chart_type)} {rec.title}"):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown(f"**Description:** {rec.description}")
                    st.markdown(f"**Reason:** {rec.reason}")
                
                with col2:
                    if st.button(f"📊 Generate", key=f"med_{i}", use_container_width=True):
                        st.session_state[f'show_chart_med_{i}'] = True
                
                if st.session_state.get(f'show_chart_med_{i}', False):
                    with st.spinner("Creating chart..."):
                        fig = _create_chart_from_recommendation(df, rec)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
    
    if low_priority:
        st.markdown("### 📈 Additional Options")
        for i, rec in enumerate(low_priority):
            with st.expander(f"{get_chart_icon(rec.chart_type)} {rec.title}"):
                st.markdown(f"**Description:** {rec.description}")
                
                if st.button(f"📊 Generate", key=f"low_{i}", use_container_width=True):
                    st.session_state[f'show_chart_low_{i}'] = True
                
                if st.session_state.get(f'show_chart_low_{i}', False):
                    with st.spinner("Creating chart..."):
                        fig = _create_chart_from_recommendation(df, rec)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
    
    # Generate all button
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        if st.button("🎨 Generate Top 4 Charts", type="primary", use_container_width=True):
            st.session_state['show_top_4'] = True
    
    with col2:
        if st.button("📊 Generate All Charts", use_container_width=True):
            st.session_state['show_all'] = True
    
    with col3:
        if st.button("🔄 Reset", use_container_width=True):
            # Clear all chart states
            for key in list(st.session_state.keys()):
                if key.startswith('show_chart_') or key in ['show_top_4', 'show_all']:
                    del st.session_state[key]
            st.rerun()
    
    # Show top 4 charts
    if st.session_state.get('show_top_4', False):
        st.markdown("---")
        st.subheader("📊 Top 4 Recommended Charts")
        
        top_4 = recommendations[:4]
        
        # Display in 2x2 grid
        row1_col1, row1_col2 = st.columns(2)
        row2_col1, row2_col2 = st.columns(2)
        
        cols = [row1_col1, row1_col2, row2_col1, row2_col2]
        
        for i, rec in enumerate(top_4):
            with cols[i]:
                st.markdown(f"**{rec.title}**")
                fig = _create_chart_from_recommendation(df, rec)
                if fig:
                    fig.update_layout(height=350)
                    st.plotly_chart(fig, use_container_width=True)
    
    # Show all charts
    if st.session_state.get('show_all', False):
        st.markdown("---")
        st.subheader("📊 All Recommended Charts")
        
        for i, rec in enumerate(recommendations):
            st.markdown(f"### {i+1}. {rec.title}")
            fig = _create_chart_from_recommendation(df, rec)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            st.markdown("---")


def _create_chart_from_recommendation(df: pd.DataFrame, rec) -> Optional[go.Figure]:
    """
    Create chart from recommendation.
    
    Args:
        df: Input dataframe
        rec: ChartRecommendation object
        
    Returns:
        Plotly figure or None
    """
    try:
        if rec.chart_type == 'histogram':
            return create_histogram(df, rec.config['column'], rec.config.get('bins', 30))
        
        elif rec.chart_type == 'boxplot':
            return create_boxplot(
                df, 
                rec.config['column'], 
                rec.config.get('group_by')
            )
        
        elif rec.chart_type == 'scatter':
            return create_scatter(df, rec.config['x'], rec.config['y'])
        
        elif rec.chart_type == 'bar':
            if rec.config.get('agg') == 'mean':
                # Aggregate data
                agg_df = df.groupby(rec.config['x'])[rec.config['y']].mean().reset_index()
                return create_bar_chart(agg_df, rec.config['x'], rec.config['y'])
            else:
                # Count by category
                count_df = df[rec.config['x']].value_counts().reset_index()
                count_df.columns = [rec.config['x'], 'count']
                return create_bar_chart(count_df, rec.config['x'], 'count')
        
        elif rec.chart_type == 'line':
            return create_line_chart(df, rec.config['x'], rec.config['y'])
        
        elif rec.chart_type == 'correlation':
            return create_correlation_heatmap(df, rec.config.get('columns'))
        
        else:
            return None
    
    except Exception as e:
        st.error(f"Error creating chart: {str(e)}")
        return None



def create_summary_cards_dashboard(df: pd.DataFrame) -> None:
    """Create dashboard with statistical summary cards."""
    from src.summary_cards import create_summary_dashboard
    create_summary_dashboard(df)

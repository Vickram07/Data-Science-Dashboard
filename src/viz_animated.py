"""Animated visualizations using Plotly."""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional, List
import streamlit as st


def create_animated_scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    animation_frame: str,
    color: Optional[str] = None,
    size: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create animated scatter plot.
    
    Args:
        df: Input dataframe
        x: X-axis column
        y: Y-axis column
        animation_frame: Column for animation frames
        color: Optional color column
        size: Optional size column
        title: Chart title
        
    Returns:
        Animated Plotly figure
    """
    if title is None:
        title = f"Animated Scatter: {y} vs {x} over {animation_frame}"
    
    fig = px.scatter(
        df,
        x=x,
        y=y,
        animation_frame=animation_frame,
        color=color,
        size=size,
        title=title,
        template="plotly_white",
        hover_data=df.columns,
        range_x=[df[x].min() * 0.9, df[x].max() * 1.1],
        range_y=[df[y].min() * 0.9, df[y].max() * 1.1]
    )
    
    fig.update_layout(
        xaxis_title=x,
        yaxis_title=y,
        hovermode='closest',
        height=600
    )
    
    return fig



def create_animated_bar_race(
    df: pd.DataFrame,
    category: str,
    value: str,
    animation_frame: str,
    n_bars: int = 10,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create animated bar chart race.
    
    Args:
        df: Input dataframe
        category: Category column
        value: Value column
        animation_frame: Column for animation frames
        n_bars: Number of top bars to show
        title: Chart title
        
    Returns:
        Animated Plotly figure
    """
    if title is None:
        title = f"Bar Chart Race: Top {n_bars} {category} by {value}"
    
    # Sort and get top N for each frame
    df_sorted = df.sort_values([animation_frame, value], ascending=[True, False])
    
    fig = px.bar(
        df_sorted,
        x=value,
        y=category,
        animation_frame=animation_frame,
        orientation='h',
        title=title,
        template="plotly_white",
        color=category,
        range_x=[0, df[value].max() * 1.1]
    )
    
    fig.update_layout(
        xaxis_title=value,
        yaxis_title="",
        showlegend=False,
        height=600
    )
    
    return fig


def create_animated_line(
    df: pd.DataFrame,
    x: str,
    y: str,
    animation_frame: str,
    color: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create animated line chart.
    
    Args:
        df: Input dataframe
        x: X-axis column
        y: Y-axis column
        animation_frame: Column for animation frames
        color: Optional color column
        title: Chart title
        
    Returns:
        Animated Plotly figure
    """
    if title is None:
        title = f"Animated Line: {y} over {x}"
    
    fig = px.line(
        df,
        x=x,
        y=y,
        animation_frame=animation_frame,
        color=color,
        title=title,
        template="plotly_white",
        markers=True
    )
    
    fig.update_layout(
        xaxis_title=x,
        yaxis_title=y,
        hovermode='x unified',
        height=600
    )
    
    return fig


def create_animated_bubble(
    df: pd.DataFrame,
    x: str,
    y: str,
    size: str,
    animation_frame: str,
    color: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create animated bubble chart.
    
    Args:
        df: Input dataframe
        x: X-axis column
        y: Y-axis column
        size: Size column
        animation_frame: Column for animation frames
        color: Optional color column
        title: Chart title
        
    Returns:
        Animated Plotly figure
    """
    if title is None:
        title = f"Animated Bubble Chart over {animation_frame}"
    
    fig = px.scatter(
        df,
        x=x,
        y=y,
        size=size,
        animation_frame=animation_frame,
        color=color,
        title=title,
        template="plotly_white",
        hover_data=df.columns,
        size_max=60
    )
    
    fig.update_layout(
        xaxis_title=x,
        yaxis_title=y,
        hovermode='closest',
        height=600
    )
    
    return fig



def create_animated_charts_ui(df: pd.DataFrame) -> None:
    """Create UI for animated visualizations."""
    
    st.header("🎬 Animated Visualizations")
    st.info("Dynamic charts with play/pause controls and frame-by-frame animation")
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    all_cols = df.columns.tolist()
    
    if len(all_cols) < 3:
        st.warning("⚠️ Need at least 3 columns for animated visualizations")
        return
    
    # Chart type selector
    chart_type = st.selectbox(
        "Select Animation Type",
        ["Animated Scatter", "Bar Chart Race", "Animated Line", "Animated Bubble"],
        help="Choose the type of animated visualization"
    )
    
    st.markdown("---")
    
    # Animated Scatter
    if chart_type == "Animated Scatter":
        st.markdown("### 🔵 Animated Scatter Plot")
        st.markdown("Watch how data points move over time or categories")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_col = st.selectbox("X-axis", numeric_cols, key="anim_scatter_x")
        
        with col2:
            y_cols = [c for c in numeric_cols if c != x_col]
            if y_cols:
                y_col = st.selectbox("Y-axis", y_cols, key="anim_scatter_y")
            else:
                st.warning("Need 2+ numeric columns")
                return
        
        with col3:
            frame_col = st.selectbox("Animation Frame", all_cols, key="anim_scatter_frame")
        
        col4, col5 = st.columns(2)
        
        with col4:
            color_options = ["None"] + categorical_cols + numeric_cols
            color_col = st.selectbox("Color By (optional)", color_options, key="anim_scatter_color")
        
        with col5:
            size_options = ["None"] + numeric_cols
            size_col = st.selectbox("Size By (optional)", size_options, key="anim_scatter_size")
        
        if st.button("🎬 Generate Animated Scatter", type="primary"):
            with st.spinner("Creating animated scatter plot..."):
                try:
                    fig = create_animated_scatter(
                        df, x_col, y_col, frame_col,
                        color=None if color_col == "None" else color_col,
                        size=None if size_col == "None" else size_col
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Animated scatter created! Click ▶️ to play")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # Bar Chart Race
    elif chart_type == "Bar Chart Race":
        st.markdown("### 📊 Bar Chart Race")
        st.markdown("Watch categories compete over time")
        
        if len(categorical_cols) < 1:
            st.warning("⚠️ Need at least 1 categorical column")
            return
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            cat_col = st.selectbox("Category", categorical_cols, key="race_cat")
        
        with col2:
            val_col = st.selectbox("Value", numeric_cols, key="race_val")
        
        with col3:
            frame_col = st.selectbox("Animation Frame", all_cols, key="race_frame")
        
        n_bars = st.slider("Number of Bars", 5, 20, 10, key="race_n")
        
        if st.button("🎬 Generate Bar Race", type="primary"):
            with st.spinner("Creating bar chart race..."):
                try:
                    fig = create_animated_bar_race(df, cat_col, val_col, frame_col, n_bars)
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Bar race created! Click ▶️ to watch the race")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # Animated Line
    elif chart_type == "Animated Line":
        st.markdown("### 📈 Animated Line Chart")
        st.markdown("See trends evolve frame by frame")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_col = st.selectbox("X-axis", all_cols, key="anim_line_x")
        
        with col2:
            y_col = st.selectbox("Y-axis", numeric_cols, key="anim_line_y")
        
        with col3:
            frame_col = st.selectbox("Animation Frame", all_cols, key="anim_line_frame")
        
        color_options = ["None"] + categorical_cols
        color_col = st.selectbox("Color By (optional)", color_options, key="anim_line_color")
        
        if st.button("🎬 Generate Animated Line", type="primary"):
            with st.spinner("Creating animated line chart..."):
                try:
                    fig = create_animated_line(
                        df, x_col, y_col, frame_col,
                        color=None if color_col == "None" else color_col
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Animated line created! Click ▶️ to play")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # Animated Bubble
    elif chart_type == "Animated Bubble":
        st.markdown("### 🫧 Animated Bubble Chart")
        st.markdown("Bubbles that grow, shrink, and move")
        
        if len(numeric_cols) < 3:
            st.warning("⚠️ Need at least 3 numeric columns")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            x_col = st.selectbox("X-axis", numeric_cols, key="anim_bubble_x")
        
        with col2:
            y_cols = [c for c in numeric_cols if c != x_col]
            y_col = st.selectbox("Y-axis", y_cols, key="anim_bubble_y")
        
        col3, col4 = st.columns(2)
        
        with col3:
            size_cols = [c for c in numeric_cols if c not in [x_col, y_col]]
            if size_cols:
                size_col = st.selectbox("Size", size_cols, key="anim_bubble_size")
            else:
                st.warning("Need 3+ numeric columns")
                return
        
        with col4:
            frame_col = st.selectbox("Animation Frame", all_cols, key="anim_bubble_frame")
        
        color_options = ["None"] + categorical_cols
        color_col = st.selectbox("Color By (optional)", color_options, key="anim_bubble_color")
        
        if st.button("🎬 Generate Animated Bubble", type="primary"):
            with st.spinner("Creating animated bubble chart..."):
                try:
                    fig = create_animated_bubble(
                        df, x_col, y_col, size_col, frame_col,
                        color=None if color_col == "None" else color_col
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Animated bubble created! Click ▶️ to play")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

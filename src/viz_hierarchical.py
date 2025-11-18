"""Hierarchical visualizations using Plotly."""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional, List
import streamlit as st


def create_sunburst(
    df: pd.DataFrame,
    path: List[str],
    values: Optional[str] = None,
    color: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create sunburst chart for hierarchical data.
    
    Args:
        df: Input dataframe
        path: List of columns defining hierarchy (outer to inner)
        values: Optional column for values
        color: Optional column for coloring
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if title is None:
        title = f"Sunburst Chart: {' → '.join(path)}"
    
    fig = px.sunburst(
        df,
        path=path,
        values=values,
        color=color,
        title=title,
        template="plotly_white"
    )
    
    fig.update_traces(textinfo="label+percent parent")
    fig.update_layout(height=700)
    
    return fig


def create_treemap(
    df: pd.DataFrame,
    path: List[str],
    values: Optional[str] = None,
    color: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create treemap for hierarchical data.
    
    Args:
        df: Input dataframe
        path: List of columns defining hierarchy
        values: Optional column for values
        color: Optional column for coloring
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if title is None:
        title = f"Treemap: {' → '.join(path)}"
    
    fig = px.treemap(
        df,
        path=path,
        values=values,
        color=color,
        title=title,
        template="plotly_white"
    )
    
    fig.update_traces(textinfo="label+value+percent parent")
    fig.update_layout(height=700)
    
    return fig



def create_icicle(
    df: pd.DataFrame,
    path: List[str],
    values: Optional[str] = None,
    color: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create icicle chart for hierarchical data.
    
    Args:
        df: Input dataframe
        path: List of columns defining hierarchy
        values: Optional column for values
        color: Optional column for coloring
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if title is None:
        title = f"Icicle Chart: {' → '.join(path)}"
    
    fig = px.icicle(
        df,
        path=path,
        values=values,
        color=color,
        title=title,
        template="plotly_white"
    )
    
    fig.update_traces(textinfo="label+percent parent")
    fig.update_layout(height=700)
    
    return fig


def create_circular_packing(
    df: pd.DataFrame,
    names: str,
    parents: str,
    values: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create circular packing chart.
    
    Args:
        df: Input dataframe
        names: Column with node names
        parents: Column with parent names
        values: Optional column for values
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if title is None:
        title = "Circular Packing Chart"
    
    fig = go.Figure(go.Sunburst(
        labels=df[names],
        parents=df[parents],
        values=df[values] if values else None,
        branchvalues="total",
        marker=dict(
            colorscale='Blues',
            cmid=df[values].mean() if values else None
        )
    ))
    
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=700
    )
    
    return fig


def create_hierarchical_charts_ui(df: pd.DataFrame) -> None:
    """Create UI for hierarchical visualizations."""
    
    st.header("🌳 Hierarchical Charts")
    st.info("Visualize nested and hierarchical data structures")
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    all_cols = df.columns.tolist()
    
    if len(categorical_cols) < 1:
        st.warning("⚠️ Need at least 1 categorical column for hierarchical charts")
        return
    
    # Chart type selector
    chart_type = st.selectbox(
        "Select Hierarchical Chart Type",
        ["Sunburst", "Treemap", "Icicle", "Circular Packing"],
        help="Choose the type of hierarchical visualization"
    )
    
    st.markdown("---")
    
    # Sunburst
    if chart_type == "Sunburst":
        st.markdown("### ☀️ Sunburst Chart")
        st.markdown("Radial hierarchical visualization from center outward")
        
        st.markdown("**Select Hierarchy Levels** (from outer to inner)")
        
        # Path selection
        path_cols = st.multiselect(
            "Hierarchy Path (select 2-4 levels)",
            categorical_cols,
            default=categorical_cols[:min(2, len(categorical_cols))],
            key="sunburst_path",
            help="Select columns in order from top level to bottom level"
        )
        
        if len(path_cols) < 1:
            st.info("Please select at least 1 hierarchy level")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            value_options = ["None"] + numeric_cols
            value_col = st.selectbox("Values (optional)", value_options, key="sunburst_value")
        
        with col2:
            color_options = ["None"] + numeric_cols + categorical_cols
            color_col = st.selectbox("Color By (optional)", color_options, key="sunburst_color")
        
        if st.button("🎨 Generate Sunburst", type="primary"):
            with st.spinner("Creating sunburst chart..."):
                try:
                    fig = create_sunburst(
                        df, path_cols,
                        values=None if value_col == "None" else value_col,
                        color=None if color_col == "None" else color_col
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Sunburst chart created! Click segments to zoom in")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.info("💡 Tip: Make sure your hierarchy levels are properly nested")
    
    # Treemap
    elif chart_type == "Treemap":
        st.markdown("### 🗺️ Treemap")
        st.markdown("Rectangular hierarchical visualization")
        
        st.markdown("**Select Hierarchy Levels**")
        
        path_cols = st.multiselect(
            "Hierarchy Path (select 2-4 levels)",
            categorical_cols,
            default=categorical_cols[:min(2, len(categorical_cols))],
            key="treemap_path"
        )
        
        if len(path_cols) < 1:
            st.info("Please select at least 1 hierarchy level")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            value_options = ["None"] + numeric_cols
            value_col = st.selectbox("Values (optional)", value_options, key="treemap_value")
        
        with col2:
            color_options = ["None"] + numeric_cols + categorical_cols
            color_col = st.selectbox("Color By (optional)", color_options, key="treemap_color")
        
        if st.button("🎨 Generate Treemap", type="primary"):
            with st.spinner("Creating treemap..."):
                try:
                    fig = create_treemap(
                        df, path_cols,
                        values=None if value_col == "None" else value_col,
                        color=None if color_col == "None" else color_col
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Treemap created! Click rectangles to zoom in")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # Icicle
    elif chart_type == "Icicle":
        st.markdown("### 🧊 Icicle Chart")
        st.markdown("Vertical hierarchical visualization")
        
        st.markdown("**Select Hierarchy Levels**")
        
        path_cols = st.multiselect(
            "Hierarchy Path (select 2-4 levels)",
            categorical_cols,
            default=categorical_cols[:min(2, len(categorical_cols))],
            key="icicle_path"
        )
        
        if len(path_cols) < 1:
            st.info("Please select at least 1 hierarchy level")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            value_options = ["None"] + numeric_cols
            value_col = st.selectbox("Values (optional)", value_options, key="icicle_value")
        
        with col2:
            color_options = ["None"] + numeric_cols + categorical_cols
            color_col = st.selectbox("Color By (optional)", color_options, key="icicle_color")
        
        if st.button("🎨 Generate Icicle", type="primary"):
            with st.spinner("Creating icicle chart..."):
                try:
                    fig = create_icicle(
                        df, path_cols,
                        values=None if value_col == "None" else value_col,
                        color=None if color_col == "None" else color_col
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Icicle chart created! Click segments to zoom in")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # Circular Packing
    elif chart_type == "Circular Packing":
        st.markdown("### ⭕ Circular Packing")
        st.markdown("Nested circles representing hierarchy")
        
        st.info("💡 This chart requires 'names' and 'parents' columns defining the hierarchy")
        
        col1, col2 = st.columns(2)
        
        with col1:
            names_col = st.selectbox("Names Column", all_cols, key="pack_names")
        
        with col2:
            parents_col = st.selectbox("Parents Column", all_cols, key="pack_parents")
        
        value_options = ["None"] + numeric_cols
        value_col = st.selectbox("Values (optional)", value_options, key="pack_value")
        
        if st.button("🎨 Generate Circular Packing", type="primary"):
            with st.spinner("Creating circular packing chart..."):
                try:
                    fig = create_circular_packing(
                        df, names_col, parents_col,
                        values=None if value_col == "None" else value_col
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Circular packing created!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.info("💡 Tip: Ensure parents column contains valid parent names or empty strings for root nodes")

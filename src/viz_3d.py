"""3D visualizations using Plotly."""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from typing import Optional, List
import streamlit as st


def create_3d_scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    z: str,
    color: Optional[str] = None,
    size: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create interactive 3D scatter plot.
    
    Args:
        df: Input dataframe
        x: X-axis column
        y: Y-axis column
        z: Z-axis column
        color: Optional color column
        size: Optional size column
        title: Chart title
        
    Returns:
        Plotly 3D figure
    """
    if title is None:
        title = f"3D Scatter: {x}, {y}, {z}"
    
    fig = px.scatter_3d(
        df,
        x=x,
        y=y,
        z=z,
        color=color,
        size=size,
        title=title,
        template="plotly_white",
        hover_data=df.columns
    )
    
    fig.update_traces(marker=dict(line=dict(width=0.5, color='DarkSlateGrey')))
    
    fig.update_layout(
        scene=dict(
            xaxis_title=x,
            yaxis_title=y,
            zaxis_title=z,
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        height=700
    )
    
    return fig


def create_3d_surface(
    df: pd.DataFrame,
    x: str,
    y: str,
    z: str,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create 3D surface plot.
    
    Args:
        df: Input dataframe
        x: X-axis column
        y: Y-axis column
        z: Z-axis column (values)
        title: Chart title
        
    Returns:
        Plotly 3D figure
    """
    if title is None:
        title = f"3D Surface: {z} over {x} and {y}"
    
    # Pivot data for surface plot
    pivot_data = df.pivot_table(values=z, index=y, columns=x, aggfunc='mean')
    
    fig = go.Figure(data=[go.Surface(
        z=pivot_data.values,
        x=pivot_data.columns,
        y=pivot_data.index,
        colorscale='Viridis'
    )])
    
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title=x,
            yaxis_title=y,
            zaxis_title=z,
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        height=700,
        template="plotly_white"
    )
    
    return fig



def create_3d_mesh(
    df: pd.DataFrame,
    x: str,
    y: str,
    z: str,
    intensity: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create 3D mesh plot.
    
    Args:
        df: Input dataframe
        x: X-axis column
        y: Y-axis column
        z: Z-axis column
        intensity: Optional intensity column for coloring
        title: Chart title
        
    Returns:
        Plotly 3D figure
    """
    if title is None:
        title = f"3D Mesh: {x}, {y}, {z}"
    
    fig = go.Figure(data=[go.Mesh3d(
        x=df[x],
        y=df[y],
        z=df[z],
        intensity=df[intensity] if intensity else None,
        colorscale='Viridis',
        opacity=0.7,
        showscale=True if intensity else False
    )])
    
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title=x,
            yaxis_title=y,
            zaxis_title=z,
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        height=700,
        template="plotly_white"
    )
    
    return fig


def create_3d_line(
    df: pd.DataFrame,
    x: str,
    y: str,
    z: str,
    color: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create 3D line plot.
    
    Args:
        df: Input dataframe
        x: X-axis column
        y: Y-axis column
        z: Z-axis column
        color: Optional color column
        title: Chart title
        
    Returns:
        Plotly 3D figure
    """
    if title is None:
        title = f"3D Line: {x}, {y}, {z}"
    
    fig = px.line_3d(
        df,
        x=x,
        y=y,
        z=z,
        color=color,
        title=title,
        template="plotly_white"
    )
    
    fig.update_layout(
        scene=dict(
            xaxis_title=x,
            yaxis_title=y,
            zaxis_title=z,
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        height=700
    )
    
    return fig


def create_3d_charts_ui(df: pd.DataFrame) -> None:
    """Create UI for 3D visualizations."""
    
    st.header("🎲 3D Visualizations")
    st.info("Interactive 3D charts with rotation and zoom controls")
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    if len(numeric_cols) < 3:
        st.warning("⚠️ Need at least 3 numeric columns for 3D visualizations")
        return
    
    # Chart type selector
    chart_type = st.selectbox(
        "Select 3D Chart Type",
        ["3D Scatter Plot", "3D Surface Plot", "3D Mesh Plot", "3D Line Plot"],
        help="Choose the type of 3D visualization"
    )
    
    st.markdown("---")
    
    # 3D Scatter Plot
    if chart_type == "3D Scatter Plot":
        st.markdown("### 🔵 3D Scatter Plot")
        st.markdown("Visualize relationships between 3 variables in 3D space")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_col = st.selectbox("X-axis", numeric_cols, key="3d_scatter_x")
        
        with col2:
            y_cols = [c for c in numeric_cols if c != x_col]
            y_col = st.selectbox("Y-axis", y_cols, key="3d_scatter_y")
        
        with col3:
            z_cols = [c for c in numeric_cols if c not in [x_col, y_col]]
            if z_cols:
                z_col = st.selectbox("Z-axis", z_cols, key="3d_scatter_z")
            else:
                st.warning("Need 3+ numeric columns")
                return
        
        col4, col5 = st.columns(2)
        
        with col4:
            color_options = ["None"] + categorical_cols + numeric_cols
            color_col = st.selectbox("Color By (optional)", color_options, key="3d_scatter_color")
        
        with col5:
            size_options = ["None"] + numeric_cols
            size_col = st.selectbox("Size By (optional)", size_options, key="3d_scatter_size")
        
        if st.button("🎨 Generate 3D Scatter", type="primary"):
            with st.spinner("Creating 3D scatter plot..."):
                try:
                    fig = create_3d_scatter(
                        df, x_col, y_col, z_col,
                        color=None if color_col == "None" else color_col,
                        size=None if size_col == "None" else size_col
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ 3D scatter plot created! Use mouse to rotate and zoom")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # 3D Surface Plot
    elif chart_type == "3D Surface Plot":
        st.markdown("### 🏔️ 3D Surface Plot")
        st.markdown("Shows continuous surface over two variables")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_col = st.selectbox("X-axis", numeric_cols, key="3d_surface_x")
        
        with col2:
            y_cols = [c for c in numeric_cols if c != x_col]
            y_col = st.selectbox("Y-axis", y_cols, key="3d_surface_y")
        
        with col3:
            z_cols = [c for c in numeric_cols if c not in [x_col, y_col]]
            if z_cols:
                z_col = st.selectbox("Z-axis (value)", z_cols, key="3d_surface_z")
            else:
                st.warning("Need 3+ numeric columns")
                return
        
        if st.button("🎨 Generate 3D Surface", type="primary"):
            with st.spinner("Creating 3D surface plot..."):
                try:
                    fig = create_3d_surface(df, x_col, y_col, z_col)
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ 3D surface plot created!")
                    st.info("💡 Data is aggregated (mean) for overlapping points")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # 3D Mesh Plot
    elif chart_type == "3D Mesh Plot":
        st.markdown("### 🕸️ 3D Mesh Plot")
        st.markdown("Creates triangulated mesh surface")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_col = st.selectbox("X-axis", numeric_cols, key="3d_mesh_x")
        
        with col2:
            y_cols = [c for c in numeric_cols if c != x_col]
            y_col = st.selectbox("Y-axis", y_cols, key="3d_mesh_y")
        
        with col3:
            z_cols = [c for c in numeric_cols if c not in [x_col, y_col]]
            if z_cols:
                z_col = st.selectbox("Z-axis", z_cols, key="3d_mesh_z")
            else:
                st.warning("Need 3+ numeric columns")
                return
        
        intensity_options = ["None"] + numeric_cols
        intensity_col = st.selectbox("Intensity (optional)", intensity_options, key="3d_mesh_intensity")
        
        if st.button("🎨 Generate 3D Mesh", type="primary"):
            with st.spinner("Creating 3D mesh plot..."):
                try:
                    fig = create_3d_mesh(
                        df, x_col, y_col, z_col,
                        intensity=None if intensity_col == "None" else intensity_col
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ 3D mesh plot created!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # 3D Line Plot
    elif chart_type == "3D Line Plot":
        st.markdown("### 📈 3D Line Plot")
        st.markdown("Shows trajectory or path in 3D space")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_col = st.selectbox("X-axis", numeric_cols, key="3d_line_x")
        
        with col2:
            y_cols = [c for c in numeric_cols if c != x_col]
            y_col = st.selectbox("Y-axis", y_cols, key="3d_line_y")
        
        with col3:
            z_cols = [c for c in numeric_cols if c not in [x_col, y_col]]
            if z_cols:
                z_col = st.selectbox("Z-axis", z_cols, key="3d_line_z")
            else:
                st.warning("Need 3+ numeric columns")
                return
        
        color_options = ["None"] + categorical_cols
        color_col = st.selectbox("Color By (optional)", color_options, key="3d_line_color")
        
        if st.button("🎨 Generate 3D Line", type="primary"):
            with st.spinner("Creating 3D line plot..."):
                try:
                    fig = create_3d_line(
                        df, x_col, y_col, z_col,
                        color=None if color_col == "None" else color_col
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ 3D line plot created!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

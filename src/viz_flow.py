"""Flow diagram visualizations using Plotly."""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from typing import Optional, List
import streamlit as st


def create_sankey(
    df: pd.DataFrame,
    source: str,
    target: str,
    value: str,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create Sankey diagram showing flows between nodes.
    
    Args:
        df: Input dataframe
        source: Source column
        target: Target column
        value: Value/weight column
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if title is None:
        title = f"Sankey Diagram: {source} → {target}"
    
    # Get unique nodes
    all_nodes = list(pd.concat([df[source], df[target]]).unique())
    node_dict = {node: idx for idx, node in enumerate(all_nodes)}
    
    # Map to indices
    source_indices = df[source].map(node_dict).tolist()
    target_indices = df[target].map(node_dict).tolist()
    values = df[value].tolist()
    
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=all_nodes,
            color="lightblue"
        ),
        link=dict(
            source=source_indices,
            target=target_indices,
            value=values,
            color="rgba(0,0,255,0.2)"
        )
    )])
    
    fig.update_layout(
        title=title,
        font=dict(size=12),
        height=600,
        template="plotly_white"
    )
    
    return fig



def create_network_graph(
    df: pd.DataFrame,
    source: str,
    target: str,
    value: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create network graph showing connections.
    
    Args:
        df: Input dataframe with edges
        source: Source node column
        target: Target node column
        value: Optional edge weight column
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if title is None:
        title = "Network Graph"
    
    # Get unique nodes
    all_nodes = list(pd.concat([df[source], df[target]]).unique())
    node_dict = {node: idx for idx, node in enumerate(all_nodes)}
    
    # Create node positions (circular layout)
    n = len(all_nodes)
    angles = np.linspace(0, 2*np.pi, n, endpoint=False)
    x_nodes = np.cos(angles)
    y_nodes = np.sin(angles)
    
    # Create edges
    edge_traces = []
    for _, row in df.iterrows():
        x0, y0 = x_nodes[node_dict[row[source]]], y_nodes[node_dict[row[source]]]
        x1, y1 = x_nodes[node_dict[row[target]]], y_nodes[node_dict[row[target]]]
        
        edge_trace = go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            mode='lines',
            line=dict(width=0.5, color='#888'),
            hoverinfo='none',
            showlegend=False
        )
        edge_traces.append(edge_trace)
    
    # Create nodes
    node_trace = go.Scatter(
        x=x_nodes,
        y=y_nodes,
        mode='markers+text',
        text=all_nodes,
        textposition="top center",
        marker=dict(
            size=20,
            color='lightblue',
            line=dict(width=2, color='darkblue')
        ),
        hoverinfo='text',
        showlegend=False
    )
    
    fig = go.Figure(data=edge_traces + [node_trace])
    
    fig.update_layout(
        title=title,
        showlegend=False,
        hovermode='closest',
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=600,
        template="plotly_white"
    )
    
    return fig



def create_chord_diagram(
    df: pd.DataFrame,
    source: str,
    target: str,
    value: str,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create chord diagram (simplified using Sankey with circular layout).
    
    Args:
        df: Input dataframe
        source: Source column
        target: Target column
        value: Value column
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if title is None:
        title = f"Chord Diagram: {source} ↔ {target}"
    
    # Use Sankey as a chord-like visualization
    return create_sankey(df, source, target, value, title)


def create_flow_diagrams_ui(df: pd.DataFrame) -> None:
    """Create UI for flow diagrams."""
    
    st.header("🌊 Flow Diagrams")
    st.info("Visualize flows, connections, and relationships between entities")
    
    all_cols = df.columns.tolist()
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    if len(all_cols) < 2:
        st.warning("⚠️ Need at least 2 columns for flow diagrams")
        return
    
    # Chart type selector
    chart_type = st.selectbox(
        "Select Flow Diagram Type",
        ["Sankey Diagram", "Network Graph", "Chord Diagram"],
        help="Choose the type of flow visualization"
    )
    
    st.markdown("---")
    
    # Sankey Diagram
    if chart_type == "Sankey Diagram":
        st.markdown("### 🌊 Sankey Diagram")
        st.markdown("Shows flows and their magnitudes between nodes")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            source_col = st.selectbox("Source", all_cols, key="sankey_source")
        
        with col2:
            target_cols = [c for c in all_cols if c != source_col]
            if target_cols:
                target_col = st.selectbox("Target", target_cols, key="sankey_target")
            else:
                st.warning("Need 2+ columns")
                return
        
        with col3:
            if numeric_cols:
                value_col = st.selectbox("Value/Weight", numeric_cols, key="sankey_value")
            else:
                st.warning("Need 1 numeric column for values")
                return
        
        if st.button("🎨 Generate Sankey", type="primary"):
            with st.spinner("Creating Sankey diagram..."):
                try:
                    # Aggregate data
                    agg_df = df.groupby([source_col, target_col])[value_col].sum().reset_index()
                    fig = create_sankey(agg_df, source_col, target_col, value_col)
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Sankey diagram created! Hover over flows to see values")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.info("💡 Tip: Make sure your data has source-target pairs")
    
    # Network Graph
    elif chart_type == "Network Graph":
        st.markdown("### 🕸️ Network Graph")
        st.markdown("Shows connections between nodes")
        
        col1, col2 = st.columns(2)
        
        with col1:
            source_col = st.selectbox("Source Node", all_cols, key="network_source")
        
        with col2:
            target_cols = [c for c in all_cols if c != source_col]
            if target_cols:
                target_col = st.selectbox("Target Node", target_cols, key="network_target")
            else:
                st.warning("Need 2+ columns")
                return
        
        value_options = ["None"] + numeric_cols
        value_col = st.selectbox("Edge Weight (optional)", value_options, key="network_value")
        
        if st.button("🎨 Generate Network", type="primary"):
            with st.spinner("Creating network graph..."):
                try:
                    # Get unique edges
                    edge_df = df[[source_col, target_col]].drop_duplicates()
                    fig = create_network_graph(
                        edge_df, source_col, target_col,
                        value=None if value_col == "None" else value_col
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Network graph created!")
                    st.info("💡 Nodes are arranged in a circle. Hover to see connections")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # Chord Diagram
    elif chart_type == "Chord Diagram":
        st.markdown("### ⭕ Chord Diagram")
        st.markdown("Shows relationships between entities in a circular layout")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            source_col = st.selectbox("Source", all_cols, key="chord_source")
        
        with col2:
            target_cols = [c for c in all_cols if c != source_col]
            if target_cols:
                target_col = st.selectbox("Target", target_cols, key="chord_target")
            else:
                st.warning("Need 2+ columns")
                return
        
        with col3:
            if numeric_cols:
                value_col = st.selectbox("Value", numeric_cols, key="chord_value")
            else:
                st.warning("Need 1 numeric column")
                return
        
        if st.button("🎨 Generate Chord", type="primary"):
            with st.spinner("Creating chord diagram..."):
                try:
                    # Aggregate data
                    agg_df = df.groupby([source_col, target_col])[value_col].sum().reset_index()
                    fig = create_chord_diagram(agg_df, source_col, target_col, value_col)
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Chord diagram created!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

"""Advanced statistical visualizations using Plotly."""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from typing import Optional, List
from scipy import stats


def create_violin_plot(
    df: pd.DataFrame,
    y: str,
    x: Optional[str] = None,
    color: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create violin plot showing distribution with box plot overlay.
    
    Args:
        df: Input dataframe
        y: Numeric column for violin
        x: Optional categorical column for grouping
        color: Optional column for color encoding
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if title is None:
        title = f"Violin Plot of {y}" + (f" by {x}" if x else "")
    
    fig = px.violin(
        df,
        y=y,
        x=x,
        color=color,
        box=True,
        points="outliers",
        title=title,
        template="plotly_white"
    )
    
    fig.update_traces(meanline_visible=True)
    fig.update_layout(
        yaxis_title=y,
        xaxis_title=x if x else "",
        hovermode='closest'
    )
    
    return fig



def create_joint_plot(
    df: pd.DataFrame,
    x: str,
    y: str,
    kind: str = 'scatter',
    title: Optional[str] = None
) -> go.Figure:
    """
    Create joint plot with marginal distributions.
    
    Args:
        df: Input dataframe
        x: X-axis column
        y: Y-axis column
        kind: Type of plot ('scatter', 'hex')
        title: Chart title
        
    Returns:
        Plotly figure with subplots
    """
    from plotly.subplots import make_subplots
    
    if title is None:
        title = f"Joint Plot: {y} vs {x}"
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        row_heights=[0.2, 0.8],
        column_widths=[0.8, 0.2],
        horizontal_spacing=0.02,
        vertical_spacing=0.02,
        specs=[[{"type": "histogram"}, None],
               [{"type": "scatter"}, {"type": "histogram"}]]
    )
    
    # Main scatter plot
    fig.add_trace(
        go.Scatter(
            x=df[x], y=df[y],
            mode='markers',
            marker=dict(size=5, opacity=0.6),
            name='Data',
            showlegend=False
        ),
        row=2, col=1
    )
    
    # Top histogram (x distribution)
    fig.add_trace(
        go.Histogram(
            x=df[x],
            name='X dist',
            marker=dict(color='lightblue'),
            showlegend=False
        ),
        row=1, col=1
    )
    
    # Right histogram (y distribution)
    fig.add_trace(
        go.Histogram(
            y=df[y],
            name='Y dist',
            marker=dict(color='lightcoral'),
            showlegend=False
        ),
        row=2, col=2
    )
    
    fig.update_xaxes(title_text=x, row=2, col=1)
    fig.update_yaxes(title_text=y, row=2, col=1)
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=600
    )
    
    return fig



def create_pair_plot(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    color: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create pair plot (scatter matrix) for multiple variables.
    
    Args:
        df: Input dataframe
        columns: List of numeric columns to include
        color: Optional column for color encoding
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if columns is None:
        columns = df.select_dtypes(include=['number']).columns.tolist()[:4]
    
    if title is None:
        title = "Pair Plot (Scatter Matrix)"
    
    fig = px.scatter_matrix(
        df,
        dimensions=columns,
        color=color,
        title=title,
        template="plotly_white"
    )
    
    fig.update_traces(diagonal_visible=False, showupperhalf=False)
    
    return fig


def create_hexbin_plot(
    df: pd.DataFrame,
    x: str,
    y: str,
    gridsize: int = 20,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create hexagonal binning plot for large datasets.
    
    Args:
        df: Input dataframe
        x: X-axis column
        y: Y-axis column
        gridsize: Number of hexagons
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if title is None:
        title = f"Hexbin Plot: {y} vs {x}"
    
    fig = go.Figure()
    
    fig.add_trace(go.Histogram2d(
        x=df[x],
        y=df[y],
        colorscale='Blues',
        nbinsx=gridsize,
        nbinsy=gridsize
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title=x,
        yaxis_title=y,
        template="plotly_white"
    )
    
    return fig



def create_ridge_plot(
    df: pd.DataFrame,
    column: str,
    group_by: str,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create ridge plot (joyplot) showing distributions by group.
    
    Args:
        df: Input dataframe
        column: Numeric column for distribution
        group_by: Categorical column for grouping
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if title is None:
        title = f"Ridge Plot: {column} by {group_by}"
    
    fig = go.Figure()
    
    groups = df[group_by].unique()
    colors = px.colors.qualitative.Plotly
    
    for i, group in enumerate(groups):
        group_data = df[df[group_by] == group][column].dropna()
        
        if len(group_data) > 0:
            # Create KDE
            kde = stats.gaussian_kde(group_data)
            x_range = np.linspace(group_data.min(), group_data.max(), 100)
            y_kde = kde(x_range)
            
            # Offset for ridge effect
            y_offset = i * 0.5
            
            fig.add_trace(go.Scatter(
                x=x_range,
                y=y_kde + y_offset,
                fill='tonexty' if i > 0 else 'tozeroy',
                name=str(group),
                line=dict(color=colors[i % len(colors)]),
                fillcolor=colors[i % len(colors)],
                opacity=0.6
            ))
    
    fig.update_layout(
        title=title,
        xaxis_title=column,
        yaxis_title="Density",
        template="plotly_white",
        showlegend=True,
        hovermode='x unified'
    )
    
    return fig


def create_statistical_charts_ui(df: pd.DataFrame) -> None:
    """
    Create UI for advanced statistical charts.
    
    Args:
        df: Input dataframe
    """
    import streamlit as st
    
    st.header("📊 Advanced Statistical Charts")
    st.info("Professional statistical visualizations for deep data analysis")
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    if len(numeric_cols) < 1:
        st.warning("⚠️ Need at least 1 numeric column for statistical charts")
        return
    
    # Chart type selector
    chart_type = st.selectbox(
        "Select Chart Type",
        ["Violin Plot", "Joint Plot", "Pair Plot", "Hexbin Plot", "Ridge Plot"],
        help="Choose the type of statistical visualization"
    )
    
    st.markdown("---")
    
    # Violin Plot
    if chart_type == "Violin Plot":
        st.markdown("### 🎻 Violin Plot")
        st.markdown("Shows distribution shape with box plot overlay")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            y_col = st.selectbox("Numeric Column", numeric_cols, key="violin_y")
        
        with col2:
            x_options = ["None"] + categorical_cols
            x_col = st.selectbox("Group By (optional)", x_options, key="violin_x")
        
        with col3:
            color_options = ["None"] + categorical_cols
            color_col = st.selectbox("Color By (optional)", color_options, key="violin_color")
        
        if st.button("🎨 Generate Violin Plot", type="primary"):
            with st.spinner("Creating violin plot..."):
                fig = create_violin_plot(
                    df,
                    y=y_col,
                    x=None if x_col == "None" else x_col,
                    color=None if color_col == "None" else color_col
                )
                st.plotly_chart(fig, use_container_width=True)
                st.success("✅ Violin plot created!")
    
    # Joint Plot
    elif chart_type == "Joint Plot":
        st.markdown("### 🔗 Joint Plot")
        st.markdown("Shows relationship with marginal distributions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            x_col = st.selectbox("X-axis", numeric_cols, key="joint_x")
        
        with col2:
            y_cols = [c for c in numeric_cols if c != x_col]
            if y_cols:
                y_col = st.selectbox("Y-axis", y_cols, key="joint_y")
            else:
                st.warning("Need at least 2 numeric columns")
                return
        
        if st.button("🎨 Generate Joint Plot", type="primary"):
            with st.spinner("Creating joint plot..."):
                fig = create_joint_plot(df, x_col, y_col)
                st.plotly_chart(fig, use_container_width=True)
                st.success("✅ Joint plot created!")
    
    # Pair Plot
    elif chart_type == "Pair Plot":
        st.markdown("### 🔢 Pair Plot (Scatter Matrix)")
        st.markdown("Shows all pairwise relationships")
        
        if len(numeric_cols) < 2:
            st.warning("⚠️ Need at least 2 numeric columns for pair plot")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            selected_cols = st.multiselect(
                "Select Columns (max 5)",
                numeric_cols,
                default=numeric_cols[:min(3, len(numeric_cols))],
                key="pair_cols"
            )
        
        with col2:
            color_options = ["None"] + categorical_cols
            color_col = st.selectbox("Color By (optional)", color_options, key="pair_color")
        
        if len(selected_cols) > 5:
            st.warning("⚠️ Please select maximum 5 columns for better visualization")
        elif len(selected_cols) >= 2:
            if st.button("🎨 Generate Pair Plot", type="primary"):
                with st.spinner("Creating pair plot..."):
                    fig = create_pair_plot(
                        df,
                        columns=selected_cols,
                        color=None if color_col == "None" else color_col
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Pair plot created!")
        else:
            st.info("Please select at least 2 columns")
    
    # Hexbin Plot
    elif chart_type == "Hexbin Plot":
        st.markdown("### ⬡ Hexbin Plot")
        st.markdown("Hexagonal binning for large datasets")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_col = st.selectbox("X-axis", numeric_cols, key="hex_x")
        
        with col2:
            y_cols = [c for c in numeric_cols if c != x_col]
            if y_cols:
                y_col = st.selectbox("Y-axis", y_cols, key="hex_y")
            else:
                st.warning("Need at least 2 numeric columns")
                return
        
        with col3:
            gridsize = st.slider("Grid Size", 10, 50, 20, key="hex_grid")
        
        if st.button("🎨 Generate Hexbin Plot", type="primary"):
            with st.spinner("Creating hexbin plot..."):
                fig = create_hexbin_plot(df, x_col, y_col, gridsize)
                st.plotly_chart(fig, use_container_width=True)
                st.success("✅ Hexbin plot created!")
    
    # Ridge Plot
    elif chart_type == "Ridge Plot":
        st.markdown("### 🏔️ Ridge Plot")
        st.markdown("Overlapping density plots by group")
        
        if len(categorical_cols) < 1:
            st.warning("⚠️ Need at least 1 categorical column for ridge plot")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            num_col = st.selectbox("Numeric Column", numeric_cols, key="ridge_num")
        
        with col2:
            cat_col = st.selectbox("Group By", categorical_cols, key="ridge_cat")
        
        if st.button("🎨 Generate Ridge Plot", type="primary"):
            with st.spinner("Creating ridge plot..."):
                try:
                    fig = create_ridge_plot(df, num_col, cat_col)
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Ridge plot created!")
                except Exception as e:
                    st.error(f"Error creating ridge plot: {str(e)}")
                    st.info("💡 Tip: Ridge plots work best with continuous numeric data")



def create_time_series_decomposition(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    period: int = 12,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create time series decomposition plot (trend, seasonal, residual).
    
    Args:
        df: Input dataframe
        date_col: Date column
        value_col: Value column
        period: Seasonal period
        title: Chart title
        
    Returns:
        Plotly figure with subplots
    """
    from plotly.subplots import make_subplots
    
    try:
        from statsmodels.tsa.seasonal import seasonal_decompose
    except ImportError:
        raise ImportError("statsmodels is required for time series decomposition. Install with: pip install statsmodels")
    
    if title is None:
        title = f"Time Series Decomposition: {value_col}"
    
    # Prepare data
    ts_data = df[[date_col, value_col]].copy()
    ts_data = ts_data.sort_values(date_col)
    ts_data = ts_data.set_index(date_col)
    
    # Perform decomposition
    decomposition = seasonal_decompose(
        ts_data[value_col],
        model='additive',
        period=period,
        extrapolate_trend='freq'
    )
    
    # Create subplots
    fig = make_subplots(
        rows=4, cols=1,
        subplot_titles=('Original', 'Trend', 'Seasonal', 'Residual'),
        vertical_spacing=0.08
    )
    
    # Original
    fig.add_trace(
        go.Scatter(x=ts_data.index, y=ts_data[value_col], name='Original', line=dict(color='blue')),
        row=1, col=1
    )
    
    # Trend
    fig.add_trace(
        go.Scatter(x=ts_data.index, y=decomposition.trend, name='Trend', line=dict(color='red')),
        row=2, col=1
    )
    
    # Seasonal
    fig.add_trace(
        go.Scatter(x=ts_data.index, y=decomposition.seasonal, name='Seasonal', line=dict(color='green')),
        row=3, col=1
    )
    
    # Residual
    fig.add_trace(
        go.Scatter(x=ts_data.index, y=decomposition.resid, name='Residual', line=dict(color='orange')),
        row=4, col=1
    )
    
    fig.update_layout(
        title=title,
        height=800,
        showlegend=False,
        template="plotly_white"
    )
    
    return fig



def create_rolling_statistics(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    window: int = 7,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create rolling statistics plot (mean and std).
    
    Args:
        df: Input dataframe
        date_col: Date column
        value_col: Value column
        window: Rolling window size
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if title is None:
        title = f"Rolling Statistics: {value_col} (window={window})"
    
    # Prepare data
    ts_data = df[[date_col, value_col]].copy()
    ts_data = ts_data.sort_values(date_col)
    
    # Calculate rolling statistics
    rolling_mean = ts_data[value_col].rolling(window=window).mean()
    rolling_std = ts_data[value_col].rolling(window=window).std()
    
    fig = go.Figure()
    
    # Original data
    fig.add_trace(go.Scatter(
        x=ts_data[date_col],
        y=ts_data[value_col],
        name='Original',
        line=dict(color='lightblue', width=1),
        opacity=0.5
    ))
    
    # Rolling mean
    fig.add_trace(go.Scatter(
        x=ts_data[date_col],
        y=rolling_mean,
        name=f'Rolling Mean ({window})',
        line=dict(color='blue', width=2)
    ))
    
    # Rolling std (as band)
    fig.add_trace(go.Scatter(
        x=ts_data[date_col],
        y=rolling_mean + rolling_std,
        name='Upper Bound',
        line=dict(width=0),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig.add_trace(go.Scatter(
        x=ts_data[date_col],
        y=rolling_mean - rolling_std,
        name='Lower Bound',
        fill='tonexty',
        fillcolor='rgba(0,100,200,0.2)',
        line=dict(width=0),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title=date_col,
        yaxis_title=value_col,
        template="plotly_white",
        hovermode='x unified'
    )
    
    return fig


def create_autocorrelation_plot(
    df: pd.DataFrame,
    value_col: str,
    lags: int = 40,
    plot_type: str = 'acf',
    title: Optional[str] = None
) -> go.Figure:
    """
    Create autocorrelation (ACF) or partial autocorrelation (PACF) plot.
    
    Args:
        df: Input dataframe
        value_col: Value column
        lags: Number of lags
        plot_type: 'acf' or 'pacf'
        title: Chart title
        
    Returns:
        Plotly figure
    """
    try:
        from statsmodels.tsa.stattools import acf, pacf
    except ImportError:
        raise ImportError("statsmodels is required for ACF/PACF plots. Install with: pip install statsmodels")
    
    if title is None:
        title = f"{'ACF' if plot_type == 'acf' else 'PACF'}: {value_col}"
    
    # Calculate ACF or PACF
    if plot_type == 'acf':
        corr_values = acf(df[value_col].dropna(), nlags=lags)
    else:
        corr_values = pacf(df[value_col].dropna(), nlags=lags)
    
    fig = go.Figure()
    
    # Add bars
    fig.add_trace(go.Bar(
        x=list(range(len(corr_values))),
        y=corr_values,
        marker_color='steelblue',
        name='Correlation'
    ))
    
    # Add confidence interval lines
    confidence_interval = 1.96 / np.sqrt(len(df))
    fig.add_hline(y=confidence_interval, line_dash="dash", line_color="red", opacity=0.5)
    fig.add_hline(y=-confidence_interval, line_dash="dash", line_color="red", opacity=0.5)
    
    fig.update_layout(
        title=title,
        xaxis_title="Lag",
        yaxis_title="Correlation",
        template="plotly_white",
        showlegend=False
    )
    
    return fig

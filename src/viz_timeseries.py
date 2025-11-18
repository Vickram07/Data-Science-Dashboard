"""Time series visualizations."""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from typing import Optional
import streamlit as st


def create_timeseries_charts_ui(df: pd.DataFrame) -> None:
    """Create UI for time series charts."""
    from src.viz_advanced import (
        create_time_series_decomposition,
        create_rolling_statistics,
        create_autocorrelation_plot
    )
    
    st.header("📈 Time Series Analysis")
    st.info("Advanced time series visualizations and analysis")
    
    # Check for datetime columns
    datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    if len(datetime_cols) == 0:
        st.warning("⚠️ No datetime columns found. Try converting a column to datetime first.")
        
        # Offer to convert
        st.markdown("### Convert Column to Datetime")
        col_to_convert = st.selectbox("Select column to convert", df.columns.tolist())
        
        if st.button("Convert to Datetime"):
            try:
                df[col_to_convert] = pd.to_datetime(df[col_to_convert])
                st.success(f"✅ Converted {col_to_convert} to datetime!")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {str(e)}")
        return
    
    if len(numeric_cols) == 0:
        st.warning("⚠️ Need at least 1 numeric column for time series analysis")
        return
    
    # Chart type selector
    chart_type = st.selectbox(
        "Select Chart Type",
        ["Time Series Decomposition", "Rolling Statistics", "Autocorrelation (ACF)", "Partial Autocorrelation (PACF)"],
        help="Choose the type of time series analysis"
    )
    
    st.markdown("---")
    
    # Time Series Decomposition
    if chart_type == "Time Series Decomposition":
        st.markdown("### 📊 Time Series Decomposition")
        st.markdown("Separates time series into trend, seasonal, and residual components")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            date_col = st.selectbox("Date Column", datetime_cols, key="decomp_date")
        
        with col2:
            value_col = st.selectbox("Value Column", numeric_cols, key="decomp_value")
        
        with col3:
            period = st.number_input("Seasonal Period", min_value=2, max_value=365, value=12, key="decomp_period")
        
        if st.button("🎨 Generate Decomposition", type="primary"):
            with st.spinner("Decomposing time series..."):
                try:
                    fig = create_time_series_decomposition(df, date_col, value_col, period)
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Decomposition complete!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.info("💡 Tip: Ensure your data has enough points for the seasonal period")

    
    # Rolling Statistics
    elif chart_type == "Rolling Statistics":
        st.markdown("### 📊 Rolling Statistics")
        st.markdown("Shows moving average and standard deviation")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            date_col = st.selectbox("Date Column", datetime_cols, key="roll_date")
        
        with col2:
            value_col = st.selectbox("Value Column", numeric_cols, key="roll_value")
        
        with col3:
            window = st.slider("Window Size", min_value=2, max_value=30, value=7, key="roll_window")
        
        if st.button("🎨 Generate Rolling Stats", type="primary"):
            with st.spinner("Calculating rolling statistics..."):
                try:
                    fig = create_rolling_statistics(df, date_col, value_col, window)
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ Rolling statistics created!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # ACF
    elif chart_type == "Autocorrelation (ACF)":
        st.markdown("### 📊 Autocorrelation Function (ACF)")
        st.markdown("Shows correlation of series with its lagged values")
        
        col1, col2 = st.columns(2)
        
        with col1:
            value_col = st.selectbox("Value Column", numeric_cols, key="acf_value")
        
        with col2:
            lags = st.slider("Number of Lags", min_value=10, max_value=100, value=40, key="acf_lags")
        
        if st.button("🎨 Generate ACF Plot", type="primary"):
            with st.spinner("Calculating autocorrelation..."):
                try:
                    fig = create_autocorrelation_plot(df, value_col, lags, 'acf')
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ ACF plot created!")
                    st.info("💡 Values outside the red dashed lines are statistically significant")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # PACF
    elif chart_type == "Partial Autocorrelation (PACF)":
        st.markdown("### 📊 Partial Autocorrelation Function (PACF)")
        st.markdown("Shows direct correlation at each lag, removing indirect effects")
        
        col1, col2 = st.columns(2)
        
        with col1:
            value_col = st.selectbox("Value Column", numeric_cols, key="pacf_value")
        
        with col2:
            lags = st.slider("Number of Lags", min_value=10, max_value=100, value=40, key="pacf_lags")
        
        if st.button("🎨 Generate PACF Plot", type="primary"):
            with st.spinner("Calculating partial autocorrelation..."):
                try:
                    fig = create_autocorrelation_plot(df, value_col, lags, 'pacf')
                    st.plotly_chart(fig, use_container_width=True)
                    st.success("✅ PACF plot created!")
                    st.info("💡 Useful for determining AR order in ARIMA models")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

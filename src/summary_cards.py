"""Statistical summary cards with icons and trend indicators."""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass


@dataclass
class SummaryCard:
    """Represents a statistical summary card."""
    
    title: str
    value: Any
    icon: str
    delta: Optional[float] = None
    delta_label: Optional[str] = None
    trend: Optional[str] = None
    description: Optional[str] = None
    color: Optional[str] = None
    sparkline_data: Optional[List[float]] = None


class StatisticalSummaryGenerator:
    """Generates statistical summary cards for datasets."""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        self.categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        self.datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    
    def generate_overview_cards(self) -> List[SummaryCard]:
        """Generate overview summary cards."""
        cards = []
        
        cards.append(SummaryCard(
            title="Total Rows",
            value=f"{len(self.df):,}",
            icon="📊",
            description="Number of records",
            color="blue"
        ))
        
        cards.append(SummaryCard(
            title="Total Columns",
            value=len(self.df.columns),
            icon="📋",
            description="Number of features",
            color="green"
        ))

        
        missing_count = self.df.isna().sum().sum()
        missing_pct = (missing_count / (len(self.df) * len(self.df.columns))) * 100
        cards.append(SummaryCard(
            title="Missing Values",
            value=f"{missing_count:,}",
            icon="❓",
            delta=missing_pct,
            delta_label=f"{missing_pct:.1f}%",
            trend='down' if missing_pct < 5 else 'up',
            description="Total missing data",
            color="red" if missing_pct > 10 else "orange" if missing_pct > 5 else "green"
        ))
        
        memory_mb = self.df.memory_usage(deep=True).sum() / 1024 / 1024
        cards.append(SummaryCard(
            title="Memory Usage",
            value=f"{memory_mb:.2f} MB",
            icon="💾",
            description="Dataset size",
            color="blue"
        ))
        
        return cards
    
    def _create_sparkline_data(self, data: pd.Series, bins: int = 20) -> List[float]:
        """Create sparkline data from series."""
        hist, _ = np.histogram(data, bins=bins)
        return hist.tolist()
    
    def generate_numeric_cards(self, column: str) -> List[SummaryCard]:
        """Generate cards for numeric column."""
        if column not in self.numeric_cols:
            return []
        
        data = self.df[column].dropna()
        if len(data) == 0:
            return []
        
        cards = []
        mean_val = data.mean()
        
        cards.append(SummaryCard(
            title=f"Mean",
            value=f"{mean_val:.2f}",
            icon="📊",
            description=f"Average {column}",
            color="blue",
            sparkline_data=self._create_sparkline_data(data)
        ))
        
        return cards



def render_summary_card(card: SummaryCard, key: str = None) -> None:
    """Render a single summary card using Streamlit."""
    
    # Determine color for metric
    delta_color = "normal"
    if card.trend == 'up' and card.color == 'red':
        delta_color = "inverse"
    elif card.trend == 'down' and card.color == 'green':
        delta_color = "normal"
    
    # Render metric
    st.metric(
        label=f"{card.icon} {card.title}",
        value=card.value,
        delta=card.delta_label if card.delta_label else None,
        delta_color=delta_color,
        help=card.description
    )
    
    # Render sparkline if available
    if card.sparkline_data:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=card.sparkline_data,
            mode='lines',
            fill='tozeroy',
            line=dict(color='lightblue', width=1),
            showlegend=False
        ))
        fig.update_layout(
            height=60,
            margin=dict(l=0, r=0, t=0, b=0),
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True, key=f"spark_{key}")


def create_summary_dashboard(df: pd.DataFrame) -> None:
    """Create complete summary dashboard with cards."""
    st.header("📊 Statistical Summary Dashboard")
    
    generator = StatisticalSummaryGenerator(df)
    
    # Overview cards
    st.subheader("Dataset Overview")
    overview_cards = generator.generate_overview_cards()
    
    cols = st.columns(len(overview_cards))
    for i, card in enumerate(overview_cards):
        with cols[i]:
            render_summary_card(card, key=f"overview_{i}")
    
    st.markdown("---")
    
    # Numeric column summaries
    if generator.numeric_cols:
        st.subheader("Numeric Columns Summary")
        
        selected_col = st.selectbox(
            "Select column to analyze",
            generator.numeric_cols,
            key="summary_col_select"
        )
        
        if selected_col:
            numeric_cards = generator.generate_numeric_cards(selected_col)
            
            cols = st.columns(len(numeric_cards))
            for i, card in enumerate(numeric_cards):
                with cols[i]:
                    render_summary_card(card, key=f"numeric_{i}")

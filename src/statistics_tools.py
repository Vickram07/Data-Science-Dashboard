"""Statistical analysis tools."""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Tuple, Optional, List
import streamlit as st


def perform_ttest(
    data1: pd.Series,
    data2: Optional[pd.Series] = None,
    test_type: str = 'independent',
    mu: float = 0
) -> Dict:
    """
    Perform t-test.
    
    Args:
        data1: First sample
        data2: Second sample (for independent/paired tests)
        test_type: 'independent', 'paired', or 'one_sample'
        mu: Population mean for one-sample test
        
    Returns:
        Dictionary with test results
    """
    if test_type == 'one_sample':
        statistic, pvalue = stats.ttest_1samp(data1.dropna(), mu)
        result = {
            'test': 'One-Sample T-Test',
            'statistic': statistic,
            'p_value': pvalue,
            'mean': data1.mean(),
            'hypothesis_mu': mu,
            'significant': pvalue < 0.05
        }
    
    elif test_type == 'independent':
        statistic, pvalue = stats.ttest_ind(data1.dropna(), data2.dropna())
        result = {
            'test': 'Independent T-Test',
            'statistic': statistic,
            'p_value': pvalue,
            'mean1': data1.mean(),
            'mean2': data2.mean(),
            'significant': pvalue < 0.05
        }
    
    else:  # paired
        statistic, pvalue = stats.ttest_rel(data1.dropna(), data2.dropna())
        result = {
            'test': 'Paired T-Test',
            'statistic': statistic,
            'p_value': pvalue,
            'mean_diff': (data1 - data2).mean(),
            'significant': pvalue < 0.05
        }
    
    return result


def perform_anova(df: pd.DataFrame, groups_col: str, values_col: str) -> Dict:
    """
    Perform one-way ANOVA.
    
    Args:
        df: Input dataframe
        groups_col: Column with group labels
        values_col: Column with values
        
    Returns:
        Dictionary with test results
    """
    groups = [group[values_col].dropna() for name, group in df.groupby(groups_col)]
    
    statistic, pvalue = stats.f_oneway(*groups)
    
    result = {
        'test': 'One-Way ANOVA',
        'f_statistic': statistic,
        'p_value': pvalue,
        'num_groups': len(groups),
        'significant': pvalue < 0.05,
        'group_means': {name: group[values_col].mean() 
                       for name, group in df.groupby(groups_col)}
    }
    
    return result



def perform_chi_square(df: pd.DataFrame, col1: str, col2: str) -> Dict:
    """
    Perform chi-square test of independence.
    
    Args:
        df: Input dataframe
        col1: First categorical column
        col2: Second categorical column
        
    Returns:
        Dictionary with test results
    """
    contingency_table = pd.crosstab(df[col1], df[col2])
    
    chi2, pvalue, dof, expected = stats.chi2_contingency(contingency_table)
    
    result = {
        'test': 'Chi-Square Test of Independence',
        'chi2_statistic': chi2,
        'p_value': pvalue,
        'degrees_of_freedom': dof,
        'significant': pvalue < 0.05,
        'contingency_table': contingency_table
    }
    
    return result


def perform_mann_whitney(data1: pd.Series, data2: pd.Series) -> Dict:
    """
    Perform Mann-Whitney U test (non-parametric alternative to t-test).
    
    Args:
        data1: First sample
        data2: Second sample
        
    Returns:
        Dictionary with test results
    """
    statistic, pvalue = stats.mannwhitneyu(data1.dropna(), data2.dropna())
    
    result = {
        'test': 'Mann-Whitney U Test',
        'u_statistic': statistic,
        'p_value': pvalue,
        'median1': data1.median(),
        'median2': data2.median(),
        'significant': pvalue < 0.05
    }
    
    return result


def perform_kruskal_wallis(df: pd.DataFrame, groups_col: str, values_col: str) -> Dict:
    """
    Perform Kruskal-Wallis test (non-parametric alternative to ANOVA).
    
    Args:
        df: Input dataframe
        groups_col: Column with group labels
        values_col: Column with values
        
    Returns:
        Dictionary with test results
    """
    groups = [group[values_col].dropna() for name, group in df.groupby(groups_col)]
    
    statistic, pvalue = stats.kruskal(*groups)
    
    result = {
        'test': 'Kruskal-Wallis Test',
        'h_statistic': statistic,
        'p_value': pvalue,
        'num_groups': len(groups),
        'significant': pvalue < 0.05,
        'group_medians': {name: group[values_col].median() 
                         for name, group in df.groupby(groups_col)}
    }
    
    return result


def create_hypothesis_testing_ui(df: pd.DataFrame) -> None:
    """Create UI for hypothesis testing."""
    
    st.header("🔬 Hypothesis Testing")
    st.info("Statistical tests to compare groups and test hypotheses")
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Test selector
    test_type = st.selectbox(
        "Select Statistical Test",
        ["T-Test", "ANOVA", "Chi-Square", "Mann-Whitney U", "Kruskal-Wallis"],
        help="Choose the appropriate test for your data"
    )
    
    st.markdown("---")
    
    # T-Test
    if test_type == "T-Test":
        st.markdown("### 📊 T-Test")
        
        t_type = st.radio(
            "Test Type",
            ["One-Sample", "Independent", "Paired"],
            horizontal=True
        )
        
        if t_type == "One-Sample":
            col = st.selectbox("Select Column", numeric_cols)
            mu = st.number_input("Population Mean (μ)", value=0.0)
            
            if st.button("Run Test", type="primary"):
                result = perform_ttest(df[col], test_type='one_sample', mu=mu)
                display_test_results(result)
        
        elif t_type == "Independent":
            col1, col2 = st.columns(2)
            with col1:
                sample1 = st.selectbox("Sample 1", numeric_cols, key="t_ind_1")
            with col2:
                sample2 = st.selectbox("Sample 2", numeric_cols, key="t_ind_2")
            
            if st.button("Run Test", type="primary"):
                result = perform_ttest(df[sample1], df[sample2], test_type='independent')
                display_test_results(result)
        
        else:  # Paired
            col1, col2 = st.columns(2)
            with col1:
                sample1 = st.selectbox("Before", numeric_cols, key="t_pair_1")
            with col2:
                sample2 = st.selectbox("After", numeric_cols, key="t_pair_2")
            
            if st.button("Run Test", type="primary"):
                result = perform_ttest(df[sample1], df[sample2], test_type='paired')
                display_test_results(result)
    
    # ANOVA
    elif test_type == "ANOVA":
        st.markdown("### 📊 One-Way ANOVA")
        
        if len(categorical_cols) < 1:
            st.warning("Need at least 1 categorical column")
            return
        
        col1, col2 = st.columns(2)
        with col1:
            groups = st.selectbox("Groups", categorical_cols)
        with col2:
            values = st.selectbox("Values", numeric_cols)
        
        if st.button("Run Test", type="primary"):
            result = perform_anova(df, groups, values)
            display_test_results(result)
    
    # Chi-Square
    elif test_type == "Chi-Square":
        st.markdown("### 📊 Chi-Square Test")
        
        if len(categorical_cols) < 2:
            st.warning("Need at least 2 categorical columns")
            return
        
        col1, col2 = st.columns(2)
        with col1:
            cat1 = st.selectbox("Variable 1", categorical_cols, key="chi_1")
        with col2:
            cat2 = st.selectbox("Variable 2", categorical_cols, key="chi_2")
        
        if st.button("Run Test", type="primary"):
            result = perform_chi_square(df, cat1, cat2)
            display_test_results(result)
            
            if 'contingency_table' in result:
                st.markdown("**Contingency Table:**")
                st.dataframe(result['contingency_table'])
    
    # Mann-Whitney
    elif test_type == "Mann-Whitney U":
        st.markdown("### 📊 Mann-Whitney U Test")
        st.info("Non-parametric alternative to independent t-test")
        
        col1, col2 = st.columns(2)
        with col1:
            sample1 = st.selectbox("Sample 1", numeric_cols, key="mw_1")
        with col2:
            sample2 = st.selectbox("Sample 2", numeric_cols, key="mw_2")
        
        if st.button("Run Test", type="primary"):
            result = perform_mann_whitney(df[sample1], df[sample2])
            display_test_results(result)
    
    # Kruskal-Wallis
    elif test_type == "Kruskal-Wallis":
        st.markdown("### 📊 Kruskal-Wallis Test")
        st.info("Non-parametric alternative to ANOVA")
        
        if len(categorical_cols) < 1:
            st.warning("Need at least 1 categorical column")
            return
        
        col1, col2 = st.columns(2)
        with col1:
            groups = st.selectbox("Groups", categorical_cols)
        with col2:
            values = st.selectbox("Values", numeric_cols)
        
        if st.button("Run Test", type="primary"):
            result = perform_kruskal_wallis(df, groups, values)
            display_test_results(result)


def compute_correlation(
    df: pd.DataFrame,
    method: str = 'pearson',
    columns: Optional[list] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute correlation matrix with p-values.
    
    Args:
        df: Input dataframe
        method: 'pearson', 'spearman', or 'kendall'
        columns: Optional list of columns to include
        
    Returns:
        Tuple of (correlation_matrix, p_value_matrix)
    """
    if columns:
        data = df[columns].select_dtypes(include=['number'])
    else:
        data = df.select_dtypes(include=['number'])
    
    n_cols = len(data.columns)
    corr_matrix = pd.DataFrame(np.zeros((n_cols, n_cols)), 
                               columns=data.columns, 
                               index=data.columns)
    pval_matrix = pd.DataFrame(np.zeros((n_cols, n_cols)), 
                               columns=data.columns, 
                               index=data.columns)
    
    for i, col1 in enumerate(data.columns):
        for j, col2 in enumerate(data.columns):
            if i == j:
                corr_matrix.iloc[i, j] = 1.0
                pval_matrix.iloc[i, j] = 0.0
            else:
                # Remove NaN values
                mask = ~(data[col1].isna() | data[col2].isna())
                x = data[col1][mask]
                y = data[col2][mask]
                
                if len(x) > 2:
                    if method == 'pearson':
                        corr, pval = stats.pearsonr(x, y)
                    elif method == 'spearman':
                        corr, pval = stats.spearmanr(x, y)
                    elif method == 'kendall':
                        corr, pval = stats.kendalltau(x, y)
                    else:
                        corr, pval = stats.pearsonr(x, y)
                    
                    corr_matrix.iloc[i, j] = corr
                    pval_matrix.iloc[i, j] = pval
                else:
                    corr_matrix.iloc[i, j] = np.nan
                    pval_matrix.iloc[i, j] = np.nan
    
    return corr_matrix, pval_matrix


def compute_partial_correlation(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    control_cols: list
) -> Dict:
    """
    Compute partial correlation controlling for other variables.
    
    Args:
        df: Input dataframe
        x_col: First variable
        y_col: Second variable
        control_cols: Variables to control for
        
    Returns:
        Dictionary with partial correlation results
    """
    from sklearn.linear_model import LinearRegression
    
    # Remove NaN values
    cols = [x_col, y_col] + control_cols
    data = df[cols].dropna()
    
    if len(data) < 10:
        return {
            'partial_correlation': np.nan,
            'error': 'Insufficient data after removing NaN values'
        }
    
    # Regress x on control variables
    X_control = data[control_cols].values
    x_resid = data[x_col] - LinearRegression().fit(X_control, data[x_col]).predict(X_control)
    
    # Regress y on control variables
    y_resid = data[y_col] - LinearRegression().fit(X_control, data[y_col]).predict(X_control)
    
    # Compute correlation of residuals
    partial_corr, pval = stats.pearsonr(x_resid, y_resid)
    
    return {
        'partial_correlation': partial_corr,
        'p_value': pval,
        'n_samples': len(data),
        'controlled_for': control_cols,
        'significant': pval < 0.05
    }


def create_correlation_analysis_ui(df: pd.DataFrame) -> None:
    """Create UI for correlation analysis."""
    import plotly.graph_objects as go
    import plotly.express as px
    
    st.header("🔗 Correlation Analysis")
    st.info("Analyze relationships between variables using different correlation methods")
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for correlation analysis")
        return
    
    # Analysis type selector
    analysis_type = st.radio(
        "Select Analysis Type",
        ["Correlation Matrix", "Pairwise Correlation", "Partial Correlation"],
        horizontal=True
    )
    
    st.markdown("---")
    
    # Correlation Matrix
    if analysis_type == "Correlation Matrix":
        st.markdown("### 📊 Correlation Matrix")
        
        col1, col2 = st.columns(2)
        with col1:
            method = st.selectbox(
                "Correlation Method",
                ["pearson", "spearman", "kendall"],
                help="Pearson: linear relationships | Spearman: monotonic relationships | Kendall: ordinal associations"
            )
        
        with col2:
            selected_cols = st.multiselect(
                "Select Columns (optional)",
                numeric_cols,
                help="Leave empty to use all numeric columns"
            )
        
        if st.button("Compute Correlations", type="primary"):
            with st.spinner("Computing correlations..."):
                cols_to_use = selected_cols if selected_cols else None
                corr_matrix, pval_matrix = compute_correlation(df, method, cols_to_use)
                
                # Display correlation heatmap
                st.markdown("#### Correlation Heatmap")
                fig = px.imshow(
                    corr_matrix,
                    text_auto=".2f",
                    aspect="auto",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title=f"{method.capitalize()} Correlation Matrix"
                )
                fig.update_layout(height=600)
                st.plotly_chart(fig, use_container_width=True)
                
                # Display p-value heatmap
                st.markdown("#### P-Value Heatmap")
                st.caption("Values < 0.05 indicate statistically significant correlations")
                
                # Create significance mask
                sig_mask = pval_matrix < 0.05
                
                fig_pval = px.imshow(
                    pval_matrix,
                    text_auto=".3f",
                    aspect="auto",
                    color_continuous_scale="Greens_r",
                    title="P-Values for Correlations"
                )
                fig_pval.update_layout(height=600)
                st.plotly_chart(fig_pval, use_container_width=True)
                
                # Top correlations
                st.markdown("#### 🔝 Top Correlations")
                
                # Extract upper triangle (avoid duplicates)
                mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
                corr_pairs = []
                
                for i in range(len(corr_matrix)):
                    for j in range(i+1, len(corr_matrix)):
                        if not np.isnan(corr_matrix.iloc[i, j]):
                            corr_pairs.append({
                                'Variable 1': corr_matrix.index[i],
                                'Variable 2': corr_matrix.columns[j],
                                'Correlation': corr_matrix.iloc[i, j],
                                'P-Value': pval_matrix.iloc[i, j],
                                'Significant': '✅' if pval_matrix.iloc[i, j] < 0.05 else '❌'
                            })
                
                # Sort by absolute correlation
                corr_pairs_df = pd.DataFrame(corr_pairs)
                corr_pairs_df['Abs_Corr'] = corr_pairs_df['Correlation'].abs()
                corr_pairs_df = corr_pairs_df.sort_values('Abs_Corr', ascending=False)
                corr_pairs_df = corr_pairs_df.drop('Abs_Corr', axis=1)
                
                st.dataframe(
                    corr_pairs_df.head(10),
                    use_container_width=True,
                    hide_index=True
                )
                
                # Summary statistics
                st.markdown("#### 📈 Summary")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    strong_corr = (corr_pairs_df['Correlation'].abs() > 0.7).sum()
                    st.metric("Strong Correlations", strong_corr, help="|r| > 0.7")
                
                with col2:
                    moderate_corr = ((corr_pairs_df['Correlation'].abs() > 0.4) & 
                                   (corr_pairs_df['Correlation'].abs() <= 0.7)).sum()
                    st.metric("Moderate Correlations", moderate_corr, help="0.4 < |r| ≤ 0.7")
                
                with col3:
                    sig_corr = (corr_pairs_df['P-Value'] < 0.05).sum()
                    st.metric("Significant Correlations", sig_corr, help="p < 0.05")
    
    # Pairwise Correlation
    elif analysis_type == "Pairwise Correlation":
        st.markdown("### 📊 Pairwise Correlation")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            var1 = st.selectbox("Variable 1", numeric_cols, key="pair_var1")
        
        with col2:
            var2 = st.selectbox("Variable 2", 
                               [c for c in numeric_cols if c != var1], 
                               key="pair_var2")
        
        with col3:
            method = st.selectbox(
                "Method",
                ["pearson", "spearman", "kendall"],
                key="pair_method"
            )
        
        if st.button("Analyze Correlation", type="primary"):
            with st.spinner("Analyzing..."):
                # Remove NaN values
                mask = ~(df[var1].isna() | df[var2].isna())
                x = df[var1][mask]
                y = df[var2][mask]
                
                if len(x) < 3:
                    st.error("Not enough data points after removing NaN values")
                    return
                
                # Compute correlation
                if method == 'pearson':
                    corr, pval = stats.pearsonr(x, y)
                elif method == 'spearman':
                    corr, pval = stats.spearmanr(x, y)
                else:
                    corr, pval = stats.kendalltau(x, y)
                
                # Display results
                st.markdown("#### 📋 Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Correlation", f"{corr:.4f}")
                
                with col2:
                    pval_str = "< 0.001" if pval < 0.001 else f"{pval:.4f}"
                    st.metric("P-Value", pval_str)
                
                with col3:
                    if pval < 0.05:
                        st.success("✅ Significant")
                    else:
                        st.info("❌ Not Significant")
                
                # Interpretation
                st.markdown("#### 💡 Interpretation")
                
                # Strength interpretation
                abs_corr = abs(corr)
                if abs_corr > 0.7:
                    strength = "strong"
                elif abs_corr > 0.4:
                    strength = "moderate"
                elif abs_corr > 0.2:
                    strength = "weak"
                else:
                    strength = "very weak"
                
                direction = "positive" if corr > 0 else "negative"
                
                st.write(f"The {method} correlation of **{corr:.4f}** indicates a "
                        f"**{strength} {direction}** relationship between {var1} and {var2}.")
                
                if pval < 0.05:
                    st.write(f"This correlation is **statistically significant** (p = {pval:.4f}), "
                            "meaning it's unlikely to be due to chance.")
                else:
                    st.write(f"This correlation is **not statistically significant** (p = {pval:.4f}), "
                            "meaning it could be due to chance.")
                
                # Scatter plot with regression line
                st.markdown("#### 📈 Scatter Plot")
                
                fig = px.scatter(
                    x=x, y=y,
                    labels={'x': var1, 'y': var2},
                    title=f"{var1} vs {var2}",
                    trendline="ols" if method == 'pearson' else None
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
    
    # Partial Correlation
    else:  # Partial Correlation
        st.markdown("### 📊 Partial Correlation")
        st.info("Measure correlation between two variables while controlling for others")
        
        if len(numeric_cols) < 3:
            st.warning("Need at least 3 numeric columns for partial correlation")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            var1 = st.selectbox("Variable 1", numeric_cols, key="partial_var1")
        
        with col2:
            var2 = st.selectbox("Variable 2", 
                               [c for c in numeric_cols if c != var1], 
                               key="partial_var2")
        
        control_vars = st.multiselect(
            "Control Variables",
            [c for c in numeric_cols if c not in [var1, var2]],
            help="Variables to control for in the analysis"
        )
        
        if control_vars and st.button("Compute Partial Correlation", type="primary"):
            with st.spinner("Computing..."):
                result = compute_partial_correlation(df, var1, var2, control_vars)
                
                if 'error' in result:
                    st.error(result['error'])
                    return
                
                # Display results
                st.markdown("#### 📋 Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Partial Correlation", f"{result['partial_correlation']:.4f}")
                
                with col2:
                    pval_str = "< 0.001" if result['p_value'] < 0.001 else f"{result['p_value']:.4f}"
                    st.metric("P-Value", pval_str)
                
                with col3:
                    if result['significant']:
                        st.success("✅ Significant")
                    else:
                        st.info("❌ Not Significant")
                
                st.metric("Sample Size", result['n_samples'])
                
                # Interpretation
                st.markdown("#### 💡 Interpretation")
                
                st.write(f"After controlling for {', '.join(control_vars)}, "
                        f"the partial correlation between {var1} and {var2} is "
                        f"**{result['partial_correlation']:.4f}**.")
                
                if result['significant']:
                    st.write("This partial correlation is **statistically significant**, "
                            "indicating a relationship that persists even after accounting "
                            "for the control variables.")
                else:
                    st.write("This partial correlation is **not statistically significant**, "
                            "suggesting the relationship may be explained by the control variables.")
        
        elif not control_vars:
            st.warning("⚠️ Please select at least one control variable")


def display_test_results(result: Dict) -> None:
    """Display test results in a formatted way."""
    
    st.markdown("### 📋 Test Results")
    
    # Test name
    st.markdown(f"**Test:** {result['test']}")
    
    # P-value with interpretation
    pval = result['p_value']
    if pval < 0.001:
        pval_str = "< 0.001"
    else:
        pval_str = f"{pval:.4f}"
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("P-Value", pval_str)
    
    with col2:
        if result['significant']:
            st.success("✅ Statistically Significant (p < 0.05)")
        else:
            st.info("❌ Not Significant (p ≥ 0.05)")
    
    # Additional statistics
    st.markdown("**Statistics:**")
    for key, value in result.items():
        if key not in ['test', 'p_value', 'significant', 'contingency_table']:
            if isinstance(value, (int, float)):
                st.write(f"- {key.replace('_', ' ').title()}: {value:.4f}")
            elif isinstance(value, dict):
                st.write(f"- {key.replace('_', ' ').title()}:")
                for k, v in value.items():
                    st.write(f"  - {k}: {v:.4f}")
    
    # Interpretation
    st.markdown("**Interpretation:**")
    if result['significant']:
        st.write("The test shows a statistically significant difference (p < 0.05). "
                "This means the observed difference is unlikely to be due to chance alone.")
    else:
        st.write("The test does not show a statistically significant difference (p ≥ 0.05). "
                "The observed difference could be due to chance.")



def fit_distributions(data: pd.Series, distributions: Optional[List[str]] = None) -> Dict:
    """
    Fit multiple distributions to data and find best fit.
    
    Args:
        data: Input data series
        distributions: List of distribution names to fit (default: common distributions)
        
    Returns:
        Dictionary with fit results for each distribution
    """
    if distributions is None:
        distributions = ['norm', 'lognorm', 'expon', 'gamma', 'beta', 'weibull_min']
    
    data_clean = data.dropna()
    
    if len(data_clean) < 10:
        return {'error': 'Insufficient data (need at least 10 points)'}
    
    results = {}
    
    for dist_name in distributions:
        try:
            dist = getattr(stats, dist_name)
            
            # Fit distribution
            params = dist.fit(data_clean)
            
            # Kolmogorov-Smirnov test
            ks_stat, ks_pval = stats.kstest(data_clean, dist_name, args=params)
            
            # Anderson-Darling test (for normal distribution)
            if dist_name == 'norm':
                ad_result = stats.anderson(data_clean, dist='norm')
                ad_stat = ad_result.statistic
                ad_critical = ad_result.critical_values[2]  # 5% significance
            else:
                ad_stat = None
                ad_critical = None
            
            # Calculate AIC and BIC
            log_likelihood = np.sum(dist.logpdf(data_clean, *params))
            k = len(params)
            n = len(data_clean)
            aic = 2 * k - 2 * log_likelihood
            bic = k * np.log(n) - 2 * log_likelihood
            
            results[dist_name] = {
                'params': params,
                'ks_statistic': ks_stat,
                'ks_pvalue': ks_pval,
                'ad_statistic': ad_stat,
                'ad_critical': ad_critical,
                'aic': aic,
                'bic': bic,
                'log_likelihood': log_likelihood
            }
            
        except Exception as e:
            results[dist_name] = {'error': str(e)}
    
    # Find best fit (lowest AIC)
    valid_results = {k: v for k, v in results.items() if 'error' not in v}
    if valid_results:
        best_fit = min(valid_results.items(), key=lambda x: x[1]['aic'])
        results['best_fit'] = best_fit[0]
    
    return results


def create_qq_plot(data: pd.Series, distribution: str = 'norm') -> go.Figure:
    """
    Create Q-Q plot comparing data to theoretical distribution.
    
    Args:
        data: Input data series
        distribution: Theoretical distribution name
        
    Returns:
        Plotly figure
    """
    data_clean = data.dropna().sort_values()
    
    # Get theoretical quantiles
    if distribution == 'norm':
        theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(data_clean)))
    elif distribution == 'uniform':
        theoretical_quantiles = stats.uniform.ppf(np.linspace(0.01, 0.99, len(data_clean)))
    else:
        dist = getattr(stats, distribution)
        params = dist.fit(data_clean)
        theoretical_quantiles = dist.ppf(np.linspace(0.01, 0.99, len(data_clean)), *params)
    
    # Create figure
    fig = go.Figure()
    
    # Add scatter plot
    fig.add_trace(go.Scatter(
        x=theoretical_quantiles,
        y=data_clean.values,
        mode='markers',
        name='Data',
        marker=dict(size=6, opacity=0.6)
    ))
    
    # Add reference line
    min_val = min(theoretical_quantiles.min(), data_clean.min())
    max_val = max(theoretical_quantiles.max(), data_clean.max())
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='Reference Line',
        line=dict(color='red', dash='dash')
    ))
    
    fig.update_layout(
        title=f'Q-Q Plot ({distribution.capitalize()} Distribution)',
        xaxis_title='Theoretical Quantiles',
        yaxis_title='Sample Quantiles',
        template='plotly_white',
        hovermode='closest'
    )
    
    return fig


def create_pp_plot(data: pd.Series, distribution: str = 'norm') -> go.Figure:
    """
    Create P-P plot comparing data to theoretical distribution.
    
    Args:
        data: Input data series
        distribution: Theoretical distribution name
        
    Returns:
        Plotly figure
    """
    data_clean = data.dropna().sort_values()
    n = len(data_clean)
    
    # Empirical probabilities
    empirical_probs = np.arange(1, n + 1) / (n + 1)
    
    # Theoretical probabilities
    if distribution == 'norm':
        dist = stats.norm
        params = dist.fit(data_clean)
        theoretical_probs = dist.cdf(data_clean, *params)
    elif distribution == 'uniform':
        dist = stats.uniform
        params = dist.fit(data_clean)
        theoretical_probs = dist.cdf(data_clean, *params)
    else:
        dist = getattr(stats, distribution)
        params = dist.fit(data_clean)
        theoretical_probs = dist.cdf(data_clean, *params)
    
    # Create figure
    fig = go.Figure()
    
    # Add scatter plot
    fig.add_trace(go.Scatter(
        x=theoretical_probs,
        y=empirical_probs,
        mode='markers',
        name='Data',
        marker=dict(size=6, opacity=0.6)
    ))
    
    # Add reference line
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Reference Line',
        line=dict(color='red', dash='dash')
    ))
    
    fig.update_layout(
        title=f'P-P Plot ({distribution.capitalize()} Distribution)',
        xaxis_title='Theoretical Probabilities',
        yaxis_title='Empirical Probabilities',
        template='plotly_white',
        hovermode='closest'
    )
    
    return fig


def perform_normality_tests(data: pd.Series) -> Dict:
    """
    Perform multiple normality tests.
    
    Args:
        data: Input data series
        
    Returns:
        Dictionary with test results
    """
    data_clean = data.dropna()
    
    if len(data_clean) < 3:
        return {'error': 'Insufficient data (need at least 3 points)'}
    
    results = {}
    
    # Shapiro-Wilk test
    if len(data_clean) <= 5000:  # Shapiro-Wilk has sample size limit
        shapiro_stat, shapiro_pval = stats.shapiro(data_clean)
        results['shapiro_wilk'] = {
            'statistic': shapiro_stat,
            'p_value': shapiro_pval,
            'normal': shapiro_pval > 0.05
        }
    
    # Kolmogorov-Smirnov test
    ks_stat, ks_pval = stats.kstest(data_clean, 'norm', args=(data_clean.mean(), data_clean.std()))
    results['kolmogorov_smirnov'] = {
        'statistic': ks_stat,
        'p_value': ks_pval,
        'normal': ks_pval > 0.05
    }
    
    # Anderson-Darling test
    ad_result = stats.anderson(data_clean, dist='norm')
    results['anderson_darling'] = {
        'statistic': ad_result.statistic,
        'critical_values': ad_result.critical_values.tolist(),
        'significance_levels': ad_result.significance_level.tolist(),
        'normal': ad_result.statistic < ad_result.critical_values[2]  # 5% level
    }
    
    # D'Agostino-Pearson test
    if len(data_clean) >= 8:
        dagostino_stat, dagostino_pval = stats.normaltest(data_clean)
        results['dagostino_pearson'] = {
            'statistic': dagostino_stat,
            'p_value': dagostino_pval,
            'normal': dagostino_pval > 0.05
        }
    
    return results


def create_distribution_analysis_ui(df: pd.DataFrame) -> None:
    """Create UI for distribution analysis."""
    import plotly.express as px
    
    st.header("📊 Distribution Analysis")
    st.info("Fit distributions, test goodness-of-fit, and visualize with Q-Q and P-P plots")
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    if len(numeric_cols) < 1:
        st.warning("Need at least 1 numeric column for distribution analysis")
        return
    
    # Analysis type selector
    analysis_type = st.radio(
        "Select Analysis Type",
        ["Distribution Fitting", "Q-Q Plot", "P-P Plot", "Normality Tests"],
        horizontal=True
    )
    
    st.markdown("---")
    
    # Distribution Fitting
    if analysis_type == "Distribution Fitting":
        st.markdown("### 📈 Distribution Fitting")
        st.markdown("Fit multiple distributions and find the best match")
        
        col1, col2 = st.columns(2)
        
        with col1:
            column = st.selectbox("Select Column", numeric_cols)
        
        with col2:
            distributions = st.multiselect(
                "Distributions to Fit",
                ['norm', 'lognorm', 'expon', 'gamma', 'beta', 'weibull_min', 'uniform'],
                default=['norm', 'lognorm', 'expon'],
                help="Select distributions to test"
            )
        
        if distributions and st.button("Fit Distributions", type="primary"):
            with st.spinner("Fitting distributions..."):
                results = fit_distributions(df[column], distributions)
                
                if 'error' in results:
                    st.error(results['error'])
                    return
                
                # Display best fit
                if 'best_fit' in results:
                    st.success(f"🏆 Best Fit: **{results['best_fit'].upper()}** (lowest AIC)")
                
                # Create results table
                st.markdown("#### 📊 Fit Results")
                
                fit_data = []
                for dist_name, result in results.items():
                    if dist_name != 'best_fit' and 'error' not in result:
                        fit_data.append({
                            'Distribution': dist_name.upper(),
                            'AIC': f"{result['aic']:.2f}",
                            'BIC': f"{result['bic']:.2f}",
                            'KS Statistic': f"{result['ks_statistic']:.4f}",
                            'KS P-Value': f"{result['ks_pvalue']:.4f}",
                            'Good Fit': '✅' if result['ks_pvalue'] > 0.05 else '❌'
                        })
                
                fit_df = pd.DataFrame(fit_data)
                fit_df = fit_df.sort_values('AIC')
                st.dataframe(fit_df, use_container_width=True, hide_index=True)
                
                # Plot histogram with fitted distributions
                st.markdown("#### 📈 Histogram with Fitted Distributions")
                
                data_clean = df[column].dropna()
                
                fig = go.Figure()
                
                # Add histogram
                fig.add_trace(go.Histogram(
                    x=data_clean,
                    name='Data',
                    opacity=0.7,
                    nbinsx=30,
                    histnorm='probability density'
                ))
                
                # Add fitted distributions
                x_range = np.linspace(data_clean.min(), data_clean.max(), 200)
                
                for dist_name in distributions[:3]:  # Limit to top 3 for clarity
                    if dist_name in results and 'error' not in results[dist_name]:
                        dist = getattr(stats, dist_name)
                        params = results[dist_name]['params']
                        y = dist.pdf(x_range, *params)
                        
                        fig.add_trace(go.Scatter(
                            x=x_range,
                            y=y,
                            name=f'{dist_name.upper()}',
                            mode='lines',
                            line=dict(width=2)
                        ))
                
                fig.update_layout(
                    title=f'Distribution Fit for {column}',
                    xaxis_title=column,
                    yaxis_title='Density',
                    template='plotly_white',
                    hovermode='x unified'
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Interpretation
                st.markdown("#### 💡 Interpretation")
                st.write("**AIC (Akaike Information Criterion):** Lower values indicate better fit")
                st.write("**KS Test:** P-value > 0.05 suggests data follows the distribution")
                st.write("**Best Practice:** Use the distribution with lowest AIC and p-value > 0.05")
    
    # Q-Q Plot
    elif analysis_type == "Q-Q Plot":
        st.markdown("### 📊 Q-Q Plot (Quantile-Quantile)")
        st.markdown("Compare sample quantiles to theoretical distribution quantiles")
        
        col1, col2 = st.columns(2)
        
        with col1:
            column = st.selectbox("Select Column", numeric_cols)
        
        with col2:
            distribution = st.selectbox(
                "Theoretical Distribution",
                ['norm', 'uniform', 'lognorm', 'expon'],
                help="Distribution to compare against"
            )
        
        if st.button("Generate Q-Q Plot", type="primary"):
            with st.spinner("Creating Q-Q plot..."):
                fig = create_qq_plot(df[column], distribution)
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("#### 💡 Interpretation")
                st.write("**Points on the line:** Data follows the theoretical distribution")
                st.write("**Points above the line:** Data has heavier right tail")
                st.write("**Points below the line:** Data has heavier left tail")
                st.write("**S-shaped curve:** Data has lighter tails than theoretical distribution")
    
    # P-P Plot
    elif analysis_type == "P-P Plot":
        st.markdown("### 📊 P-P Plot (Probability-Probability)")
        st.markdown("Compare cumulative probabilities to theoretical distribution")
        
        col1, col2 = st.columns(2)
        
        with col1:
            column = st.selectbox("Select Column", numeric_cols)
        
        with col2:
            distribution = st.selectbox(
                "Theoretical Distribution",
                ['norm', 'uniform', 'lognorm', 'expon'],
                help="Distribution to compare against"
            )
        
        if st.button("Generate P-P Plot", type="primary"):
            with st.spinner("Creating P-P plot..."):
                fig = create_pp_plot(df[column], distribution)
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("#### 💡 Interpretation")
                st.write("**Points on the line:** Data follows the theoretical distribution")
                st.write("**Points above the line:** Empirical probabilities are higher")
                st.write("**Points below the line:** Empirical probabilities are lower")
                st.write("**Better for:** Detecting differences in the center of the distribution")
    
    # Normality Tests
    else:  # Normality Tests
        st.markdown("### 📊 Normality Tests")
        st.markdown("Test if data follows a normal distribution")
        
        column = st.selectbox("Select Column", numeric_cols)
        
        if st.button("Run Normality Tests", type="primary"):
            with st.spinner("Running tests..."):
                results = perform_normality_tests(df[column])
                
                if 'error' in results:
                    st.error(results['error'])
                    return
                
                # Display results
                st.markdown("#### 📋 Test Results")
                
                # Shapiro-Wilk
                if 'shapiro_wilk' in results:
                    st.markdown("**Shapiro-Wilk Test**")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Statistic", f"{results['shapiro_wilk']['statistic']:.4f}")
                    with col2:
                        pval = results['shapiro_wilk']['p_value']
                        pval_str = "< 0.001" if pval < 0.001 else f"{pval:.4f}"
                        st.metric("P-Value", pval_str)
                    with col3:
                        if results['shapiro_wilk']['normal']:
                            st.success("✅ Normal")
                        else:
                            st.error("❌ Not Normal")
                    
                    st.markdown("---")
                
                # Kolmogorov-Smirnov
                if 'kolmogorov_smirnov' in results:
                    st.markdown("**Kolmogorov-Smirnov Test**")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Statistic", f"{results['kolmogorov_smirnov']['statistic']:.4f}")
                    with col2:
                        pval = results['kolmogorov_smirnov']['p_value']
                        pval_str = "< 0.001" if pval < 0.001 else f"{pval:.4f}"
                        st.metric("P-Value", pval_str)
                    with col3:
                        if results['kolmogorov_smirnov']['normal']:
                            st.success("✅ Normal")
                        else:
                            st.error("❌ Not Normal")
                    
                    st.markdown("---")
                
                # Anderson-Darling
                if 'anderson_darling' in results:
                    st.markdown("**Anderson-Darling Test**")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Statistic", f"{results['anderson_darling']['statistic']:.4f}")
                    with col2:
                        if results['anderson_darling']['normal']:
                            st.success("✅ Normal (at 5% level)")
                        else:
                            st.error("❌ Not Normal (at 5% level)")
                    
                    st.markdown("---")
                
                # D'Agostino-Pearson
                if 'dagostino_pearson' in results:
                    st.markdown("**D'Agostino-Pearson Test**")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Statistic", f"{results['dagostino_pearson']['statistic']:.4f}")
                    with col2:
                        pval = results['dagostino_pearson']['p_value']
                        pval_str = "< 0.001" if pval < 0.001 else f"{pval:.4f}"
                        st.metric("P-Value", pval_str)
                    with col3:
                        if results['dagostino_pearson']['normal']:
                            st.success("✅ Normal")
                        else:
                            st.error("❌ Not Normal")
                
                # Overall conclusion
                st.markdown("#### 🎯 Overall Conclusion")
                
                normal_count = sum([
                    results.get('shapiro_wilk', {}).get('normal', False),
                    results.get('kolmogorov_smirnov', {}).get('normal', False),
                    results.get('anderson_darling', {}).get('normal', False),
                    results.get('dagostino_pearson', {}).get('normal', False)
                ])
                
                total_tests = len([k for k in results.keys() if k != 'error'])
                
                if normal_count == total_tests:
                    st.success(f"✅ All {total_tests} tests suggest data is normally distributed")
                elif normal_count > total_tests / 2:
                    st.warning(f"⚠️ {normal_count}/{total_tests} tests suggest normality - results are mixed")
                else:
                    st.error(f"❌ {normal_count}/{total_tests} tests suggest normality - data likely not normal")
                
                # Histogram with normal curve
                st.markdown("#### 📈 Distribution Visualization")
                
                data_clean = df[column].dropna()
                
                fig = go.Figure()
                
                # Histogram
                fig.add_trace(go.Histogram(
                    x=data_clean,
                    name='Data',
                    opacity=0.7,
                    nbinsx=30,
                    histnorm='probability density'
                ))
                
                # Normal curve
                x_range = np.linspace(data_clean.min(), data_clean.max(), 200)
                y_normal = stats.norm.pdf(x_range, data_clean.mean(), data_clean.std())
                
                fig.add_trace(go.Scatter(
                    x=x_range,
                    y=y_normal,
                    name='Normal Distribution',
                    mode='lines',
                    line=dict(color='red', width=2)
                ))
                
                fig.update_layout(
                    title=f'Distribution of {column} vs Normal',
                    xaxis_title=column,
                    yaxis_title='Density',
                    template='plotly_white'
                )
                
                st.plotly_chart(fig, use_container_width=True)



def detect_outliers_iqr(data: pd.Series, multiplier: float = 1.5) -> Tuple[pd.Series, Dict]:
    """
    Detect outliers using Interquartile Range (IQR) method.
    
    Args:
        data: Input data series
        multiplier: IQR multiplier (default 1.5)
        
    Returns:
        Tuple of (outlier_mask, statistics)
    """
    data_clean = data.dropna()
    
    Q1 = data_clean.quantile(0.25)
    Q3 = data_clean.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    outlier_mask = (data < lower_bound) | (data > upper_bound)
    
    stats_dict = {
        'method': 'IQR',
        'Q1': Q1,
        'Q3': Q3,
        'IQR': IQR,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'n_outliers': outlier_mask.sum(),
        'outlier_percentage': (outlier_mask.sum() / len(data_clean)) * 100
    }
    
    return outlier_mask, stats_dict


def detect_outliers_zscore(data: pd.Series, threshold: float = 3.0) -> Tuple[pd.Series, Dict]:
    """
    Detect outliers using Z-score method.
    
    Args:
        data: Input data series
        threshold: Z-score threshold (default 3.0)
        
    Returns:
        Tuple of (outlier_mask, statistics)
    """
    data_clean = data.dropna()
    
    mean = data_clean.mean()
    std = data_clean.std()
    
    z_scores = np.abs((data - mean) / std)
    outlier_mask = z_scores > threshold
    
    stats_dict = {
        'method': 'Z-Score',
        'mean': mean,
        'std': std,
        'threshold': threshold,
        'n_outliers': outlier_mask.sum(),
        'outlier_percentage': (outlier_mask.sum() / len(data_clean)) * 100,
        'max_zscore': z_scores.max()
    }
    
    return outlier_mask, stats_dict


def detect_outliers_isolation_forest(
    df: pd.DataFrame, 
    columns: List[str],
    contamination: float = 0.1
) -> Tuple[pd.Series, Dict]:
    """
    Detect outliers using Isolation Forest.
    
    Args:
        df: Input dataframe
        columns: Columns to use for detection
        contamination: Expected proportion of outliers
        
    Returns:
        Tuple of (outlier_mask, statistics)
    """
    from sklearn.ensemble import IsolationForest
    
    data = df[columns].dropna()
    
    if len(data) < 10:
        return pd.Series([False] * len(df), index=df.index), {
            'error': 'Insufficient data (need at least 10 points)'
        }
    
    iso_forest = IsolationForest(contamination=contamination, random_state=42)
    predictions = iso_forest.fit_predict(data)
    
    # -1 for outliers, 1 for inliers
    outlier_mask = pd.Series([False] * len(df), index=df.index)
    outlier_mask.loc[data.index] = predictions == -1
    
    stats_dict = {
        'method': 'Isolation Forest',
        'contamination': contamination,
        'n_outliers': outlier_mask.sum(),
        'outlier_percentage': (outlier_mask.sum() / len(data)) * 100
    }
    
    return outlier_mask, stats_dict


def detect_outliers_lof(
    df: pd.DataFrame,
    columns: List[str],
    n_neighbors: int = 20,
    contamination: float = 0.1
) -> Tuple[pd.Series, Dict]:
    """
    Detect outliers using Local Outlier Factor (LOF).
    
    Args:
        df: Input dataframe
        columns: Columns to use for detection
        n_neighbors: Number of neighbors to consider
        contamination: Expected proportion of outliers
        
    Returns:
        Tuple of (outlier_mask, statistics)
    """
    from sklearn.neighbors import LocalOutlierFactor
    
    data = df[columns].dropna()
    
    if len(data) < n_neighbors + 1:
        return pd.Series([False] * len(df), index=df.index), {
            'error': f'Insufficient data (need at least {n_neighbors + 1} points)'
        }
    
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    predictions = lof.fit_predict(data)
    
    # -1 for outliers, 1 for inliers
    outlier_mask = pd.Series([False] * len(df), index=df.index)
    outlier_mask.loc[data.index] = predictions == -1
    
    stats_dict = {
        'method': 'Local Outlier Factor',
        'n_neighbors': n_neighbors,
        'contamination': contamination,
        'n_outliers': outlier_mask.sum(),
        'outlier_percentage': (outlier_mask.sum() / len(data)) * 100
    }
    
    return outlier_mask, stats_dict


def create_outlier_visualization(
    df: pd.DataFrame,
    column: str,
    outlier_mask: pd.Series,
    method: str
) -> go.Figure:
    """
    Create visualization for outliers.
    
    Args:
        df: Input dataframe
        column: Column name
        outlier_mask: Boolean mask for outliers
        method: Detection method name
        
    Returns:
        Plotly figure
    """
    from plotly.subplots import make_subplots
    
    # Create subplots
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Box Plot with Outliers', 'Scatter Plot with Outliers'),
        column_widths=[0.4, 0.6]
    )
    
    data_clean = df[column].dropna()
    outliers = df[column][outlier_mask]
    inliers = df[column][~outlier_mask]
    
    # Box plot
    fig.add_trace(
        go.Box(
            y=data_clean,
            name='All Data',
            marker_color='lightblue',
            boxmean='sd'
        ),
        row=1, col=1
    )
    
    # Scatter plot
    fig.add_trace(
        go.Scatter(
            x=inliers.index,
            y=inliers.values,
            mode='markers',
            name='Inliers',
            marker=dict(color='blue', size=6, opacity=0.6)
        ),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Scatter(
            x=outliers.index,
            y=outliers.values,
            mode='markers',
            name='Outliers',
            marker=dict(color='red', size=8, symbol='x')
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        title=f'Outlier Detection: {method}',
        showlegend=True,
        template='plotly_white',
        height=500
    )
    
    fig.update_xaxes(title_text="Index", row=1, col=2)
    fig.update_yaxes(title_text=column, row=1, col=1)
    fig.update_yaxes(title_text=column, row=1, col=2)
    
    return fig


def create_outlier_detection_ui(df: pd.DataFrame) -> None:
    """Create UI for outlier detection."""
    
    st.header("🎯 Outlier Detection")
    st.info("Detect anomalies and outliers using multiple statistical and machine learning methods")
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    if len(numeric_cols) < 1:
        st.warning("Need at least 1 numeric column for outlier detection")
        return
    
    # Method selector
    method = st.selectbox(
        "Select Detection Method",
        ["IQR (Interquartile Range)", "Z-Score", "Isolation Forest", "Local Outlier Factor (LOF)"],
        help="Choose the method for detecting outliers"
    )
    
    st.markdown("---")
    
    # IQR Method
    if method == "IQR (Interquartile Range)":
        st.markdown("### 📊 IQR Method")
        st.markdown("Detects outliers based on the interquartile range")
        
        col1, col2 = st.columns(2)
        
        with col1:
            column = st.selectbox("Select Column", numeric_cols)
        
        with col2:
            multiplier = st.slider(
                "IQR Multiplier",
                min_value=1.0,
                max_value=3.0,
                value=1.5,
                step=0.1,
                help="1.5 = standard, 3.0 = extreme outliers only"
            )
        
        if st.button("Detect Outliers", type="primary"):
            with st.spinner("Detecting outliers..."):
                outlier_mask, stats = detect_outliers_iqr(df[column], multiplier)
                
                # Display statistics
                st.markdown("#### 📊 Detection Results")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Points", len(df[column].dropna()))
                with col2:
                    st.metric("Outliers Found", stats['n_outliers'])
                with col3:
                    st.metric("Outlier %", f"{stats['outlier_percentage']:.2f}%")
                with col4:
                    st.metric("IQR", f"{stats['IQR']:.2f}")
                
                # Bounds
                st.markdown("**Bounds:**")
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"Lower Bound: **{stats['lower_bound']:.2f}**")
                with col2:
                    st.write(f"Upper Bound: **{stats['upper_bound']:.2f}**")
                
                # Visualization
                st.markdown("#### 📈 Visualization")
                fig = create_outlier_visualization(df, column, outlier_mask, "IQR")
                st.plotly_chart(fig, use_container_width=True)
                
                # Outlier values
                if stats['n_outliers'] > 0:
                    st.markdown("#### 🔍 Outlier Values")
                    outlier_df = df[outlier_mask][[column]].copy()
                    outlier_df['Index'] = outlier_df.index
                    outlier_df = outlier_df[['Index', column]]
                    st.dataframe(outlier_df.head(20), use_container_width=True, hide_index=True)
                    
                    if len(outlier_df) > 20:
                        st.info(f"Showing first 20 of {len(outlier_df)} outliers")
    
    # Z-Score Method
    elif method == "Z-Score":
        st.markdown("### 📊 Z-Score Method")
        st.markdown("Detects outliers based on standard deviations from the mean")
        
        col1, col2 = st.columns(2)
        
        with col1:
            column = st.selectbox("Select Column", numeric_cols)
        
        with col2:
            threshold = st.slider(
                "Z-Score Threshold",
                min_value=2.0,
                max_value=4.0,
                value=3.0,
                step=0.1,
                help="3.0 = standard (99.7% rule)"
            )
        
        if st.button("Detect Outliers", type="primary"):
            with st.spinner("Detecting outliers..."):
                outlier_mask, stats = detect_outliers_zscore(df[column], threshold)
                
                # Display statistics
                st.markdown("#### 📊 Detection Results")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Points", len(df[column].dropna()))
                with col2:
                    st.metric("Outliers Found", stats['n_outliers'])
                with col3:
                    st.metric("Outlier %", f"{stats['outlier_percentage']:.2f}%")
                with col4:
                    st.metric("Max Z-Score", f"{stats['max_zscore']:.2f}")
                
                # Statistics
                st.markdown("**Statistics:**")
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"Mean: **{stats['mean']:.2f}**")
                with col2:
                    st.write(f"Std Dev: **{stats['std']:.2f}**")
                
                # Visualization
                st.markdown("#### 📈 Visualization")
                fig = create_outlier_visualization(df, column, outlier_mask, "Z-Score")
                st.plotly_chart(fig, use_container_width=True)
                
                # Outlier values
                if stats['n_outliers'] > 0:
                    st.markdown("#### 🔍 Outlier Values")
                    outlier_df = df[outlier_mask][[column]].copy()
                    outlier_df['Index'] = outlier_df.index
                    outlier_df['Z-Score'] = np.abs((df[column][outlier_mask] - stats['mean']) / stats['std'])
                    outlier_df = outlier_df[['Index', column, 'Z-Score']]
                    outlier_df = outlier_df.sort_values('Z-Score', ascending=False)
                    st.dataframe(outlier_df.head(20), use_container_width=True, hide_index=True)
                    
                    if len(outlier_df) > 20:
                        st.info(f"Showing first 20 of {len(outlier_df)} outliers")
    
    # Isolation Forest
    elif method == "Isolation Forest":
        st.markdown("### 🌲 Isolation Forest")
        st.markdown("Machine learning method for detecting outliers in multivariate data")
        
        col1, col2 = st.columns(2)
        
        with col1:
            selected_cols = st.multiselect(
                "Select Columns",
                numeric_cols,
                default=numeric_cols[:min(3, len(numeric_cols))],
                help="Select features for multivariate outlier detection"
            )
        
        with col2:
            contamination = st.slider(
                "Expected Outlier Proportion",
                min_value=0.01,
                max_value=0.5,
                value=0.1,
                step=0.01,
                help="Expected proportion of outliers in the data"
            )
        
        if selected_cols and st.button("Detect Outliers", type="primary"):
            with st.spinner("Training Isolation Forest..."):
                outlier_mask, stats = detect_outliers_isolation_forest(df, selected_cols, contamination)
                
                if 'error' in stats:
                    st.error(stats['error'])
                    return
                
                # Display statistics
                st.markdown("#### 📊 Detection Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Points", len(df[selected_cols].dropna()))
                with col2:
                    st.metric("Outliers Found", stats['n_outliers'])
                with col3:
                    st.metric("Outlier %", f"{stats['outlier_percentage']:.2f}%")
                
                # Visualization (use first column for univariate plot)
                st.markdown("#### 📈 Visualization")
                fig = create_outlier_visualization(df, selected_cols[0], outlier_mask, "Isolation Forest")
                st.plotly_chart(fig, use_container_width=True)
                
                # If 2+ columns, create scatter plot
                if len(selected_cols) >= 2:
                    st.markdown("#### 🔍 Multivariate View")
                    
                    fig = go.Figure()
                    
                    inliers = df[~outlier_mask]
                    outliers = df[outlier_mask]
                    
                    fig.add_trace(go.Scatter(
                        x=inliers[selected_cols[0]],
                        y=inliers[selected_cols[1]],
                        mode='markers',
                        name='Inliers',
                        marker=dict(color='blue', size=6, opacity=0.6)
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=outliers[selected_cols[0]],
                        y=outliers[selected_cols[1]],
                        mode='markers',
                        name='Outliers',
                        marker=dict(color='red', size=8, symbol='x')
                    ))
                    
                    fig.update_layout(
                        title=f'{selected_cols[1]} vs {selected_cols[0]}',
                        xaxis_title=selected_cols[0],
                        yaxis_title=selected_cols[1],
                        template='plotly_white'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                # Outlier values
                if stats['n_outliers'] > 0:
                    st.markdown("#### 📋 Outlier Records")
                    outlier_df = df[outlier_mask][selected_cols].copy()
                    outlier_df['Index'] = outlier_df.index
                    outlier_df = outlier_df[['Index'] + selected_cols]
                    st.dataframe(outlier_df.head(20), use_container_width=True, hide_index=True)
                    
                    if len(outlier_df) > 20:
                        st.info(f"Showing first 20 of {len(outlier_df)} outliers")
        
        elif not selected_cols:
            st.warning("⚠️ Please select at least one column")
    
    # Local Outlier Factor
    else:  # LOF
        st.markdown("### 🎯 Local Outlier Factor (LOF)")
        st.markdown("Detects outliers based on local density deviation")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            selected_cols = st.multiselect(
                "Select Columns",
                numeric_cols,
                default=numeric_cols[:min(3, len(numeric_cols))],
                help="Select features for multivariate outlier detection"
            )
        
        with col2:
            n_neighbors = st.slider(
                "Number of Neighbors",
                min_value=5,
                max_value=50,
                value=20,
                help="Number of neighbors to consider"
            )
        
        with col3:
            contamination = st.slider(
                "Expected Outlier Proportion",
                min_value=0.01,
                max_value=0.5,
                value=0.1,
                step=0.01
            )
        
        if selected_cols and st.button("Detect Outliers", type="primary"):
            with st.spinner("Computing Local Outlier Factors..."):
                outlier_mask, stats = detect_outliers_lof(df, selected_cols, n_neighbors, contamination)
                
                if 'error' in stats:
                    st.error(stats['error'])
                    return
                
                # Display statistics
                st.markdown("#### 📊 Detection Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Points", len(df[selected_cols].dropna()))
                with col2:
                    st.metric("Outliers Found", stats['n_outliers'])
                with col3:
                    st.metric("Outlier %", f"{stats['outlier_percentage']:.2f}%")
                
                # Visualization
                st.markdown("#### 📈 Visualization")
                fig = create_outlier_visualization(df, selected_cols[0], outlier_mask, "LOF")
                st.plotly_chart(fig, use_container_width=True)
                
                # If 2+ columns, create scatter plot
                if len(selected_cols) >= 2:
                    st.markdown("#### 🔍 Multivariate View")
                    
                    fig = go.Figure()
                    
                    inliers = df[~outlier_mask]
                    outliers = df[outlier_mask]
                    
                    fig.add_trace(go.Scatter(
                        x=inliers[selected_cols[0]],
                        y=inliers[selected_cols[1]],
                        mode='markers',
                        name='Inliers',
                        marker=dict(color='blue', size=6, opacity=0.6)
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=outliers[selected_cols[0]],
                        y=outliers[selected_cols[1]],
                        mode='markers',
                        name='Outliers',
                        marker=dict(color='red', size=8, symbol='x')
                    ))
                    
                    fig.update_layout(
                        title=f'{selected_cols[1]} vs {selected_cols[0]}',
                        xaxis_title=selected_cols[0],
                        yaxis_title=selected_cols[1],
                        template='plotly_white'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                # Outlier values
                if stats['n_outliers'] > 0:
                    st.markdown("#### 📋 Outlier Records")
                    outlier_df = df[outlier_mask][selected_cols].copy()
                    outlier_df['Index'] = outlier_df.index
                    outlier_df = outlier_df[['Index'] + selected_cols]
                    st.dataframe(outlier_df.head(20), use_container_width=True, hide_index=True)
                    
                    if len(outlier_df) > 20:
                        st.info(f"Showing first 20 of {len(outlier_df)} outliers")
        
        elif not selected_cols:
            st.warning("⚠️ Please select at least one column")



def detect_outliers_iqr(data: pd.Series, multiplier: float = 1.5) -> Dict:
    """
    Detect outliers using Interquartile Range (IQR) method.
    
    Args:
        data: Input data series
        multiplier: IQR multiplier (default 1.5 for standard, 3.0 for extreme)
        
    Returns:
        Dictionary with outlier information
    """
    data_clean = data.dropna()
    
    if len(data_clean) < 4:
        return {'error': 'Insufficient data (need at least 4 points)'}
    
    Q1 = data_clean.quantile(0.25)
    Q3 = data_clean.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    outliers = data_clean[(data_clean < lower_bound) | (data_clean > upper_bound)]
    outlier_indices = outliers.index.tolist()
    
    return {
        'method': 'IQR',
        'n_outliers': len(outliers),
        'outlier_percentage': (len(outliers) / len(data_clean)) * 100,
        'outlier_indices': outlier_indices,
        'outlier_values': outliers.tolist(),
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'Q1': Q1,
        'Q3': Q3,
        'IQR': IQR
    }


def detect_outliers_zscore(data: pd.Series, threshold: float = 3.0) -> Dict:
    """
    Detect outliers using Z-score method.
    
    Args:
        data: Input data series
        threshold: Z-score threshold (default 3.0)
        
    Returns:
        Dictionary with outlier information
    """
    data_clean = data.dropna()
    
    if len(data_clean) < 3:
        return {'error': 'Insufficient data (need at least 3 points)'}
    
    mean = data_clean.mean()
    std = data_clean.std()
    
    if std == 0:
        return {'error': 'Standard deviation is zero - no variation in data'}
    
    z_scores = np.abs((data_clean - mean) / std)
    outliers = data_clean[z_scores > threshold]
    outlier_indices = outliers.index.tolist()
    outlier_zscores = z_scores[z_scores > threshold].tolist()
    
    return {
        'method': 'Z-Score',
        'n_outliers': len(outliers),
        'outlier_percentage': (len(outliers) / len(data_clean)) * 100,
        'outlier_indices': outlier_indices,
        'outlier_values': outliers.tolist(),
        'outlier_zscores': outlier_zscores,
        'threshold': threshold,
        'mean': mean,
        'std': std
    }


def detect_outliers_isolation_forest(
    df: pd.DataFrame, 
    columns: List[str],
    contamination: float = 0.1
) -> Dict:
    """
    Detect outliers using Isolation Forest algorithm.
    
    Args:
        df: Input dataframe
        columns: Columns to use for detection
        contamination: Expected proportion of outliers (default 0.1)
        
    Returns:
        Dictionary with outlier information
    """
    from sklearn.ensemble import IsolationForest
    
    data = df[columns].dropna()
    
    if len(data) < 10:
        return {'error': 'Insufficient data (need at least 10 points)'}
    
    # Fit Isolation Forest
    iso_forest = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=100
    )
    
    predictions = iso_forest.fit_predict(data)
    scores = iso_forest.score_samples(data)
    
    # -1 indicates outlier, 1 indicates inlier
    outlier_mask = predictions == -1
    outlier_indices = data[outlier_mask].index.tolist()
    
    return {
        'method': 'Isolation Forest',
        'n_outliers': outlier_mask.sum(),
        'outlier_percentage': (outlier_mask.sum() / len(data)) * 100,
        'outlier_indices': outlier_indices,
        'anomaly_scores': scores.tolist(),
        'contamination': contamination,
        'n_features': len(columns)
    }


def detect_outliers_lof(
    df: pd.DataFrame,
    columns: List[str],
    n_neighbors: int = 20,
    contamination: float = 0.1
) -> Dict:
    """
    Detect outliers using Local Outlier Factor (LOF).
    
    Args:
        df: Input dataframe
        columns: Columns to use for detection
        n_neighbors: Number of neighbors to consider
        contamination: Expected proportion of outliers
        
    Returns:
        Dictionary with outlier information
    """
    from sklearn.neighbors import LocalOutlierFactor
    
    data = df[columns].dropna()
    
    if len(data) < n_neighbors + 1:
        return {'error': f'Insufficient data (need at least {n_neighbors + 1} points)'}
    
    # Fit LOF
    lof = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination
    )
    
    predictions = lof.fit_predict(data)
    scores = lof.negative_outlier_factor_
    
    # -1 indicates outlier, 1 indicates inlier
    outlier_mask = predictions == -1
    outlier_indices = data[outlier_mask].index.tolist()
    
    return {
        'method': 'Local Outlier Factor',
        'n_outliers': outlier_mask.sum(),
        'outlier_percentage': (outlier_mask.sum() / len(data)) * 100,
        'outlier_indices': outlier_indices,
        'lof_scores': scores.tolist(),
        'n_neighbors': n_neighbors,
        'contamination': contamination,
        'n_features': len(columns)
    }


def create_outlier_visualization(
    df: pd.DataFrame,
    column: str,
    outlier_result: Dict
) -> go.Figure:
    """
    Create visualization for outlier detection results.
    
    Args:
        df: Input dataframe
        column: Column name
        outlier_result: Result from outlier detection function
        
    Returns:
        Plotly figure
    """
    data_clean = df[column].dropna()
    outlier_indices = outlier_result.get('outlier_indices', [])
    
    # Create masks
    is_outlier = data_clean.index.isin(outlier_indices)
    
    fig = go.Figure()
    
    # Add normal points
    fig.add_trace(go.Scatter(
        x=data_clean[~is_outlier].index,
        y=data_clean[~is_outlier].values,
        mode='markers',
        name='Normal',
        marker=dict(size=6, color='blue', opacity=0.6)
    ))
    
    # Add outliers
    if len(outlier_indices) > 0:
        fig.add_trace(go.Scatter(
            x=data_clean[is_outlier].index,
            y=data_clean[is_outlier].values,
            mode='markers',
            name='Outliers',
            marker=dict(size=10, color='red', symbol='x', line=dict(width=2))
        ))
    
    # Add bounds if available (for IQR method)
    if 'lower_bound' in outlier_result and 'upper_bound' in outlier_result:
        fig.add_hline(
            y=outlier_result['lower_bound'],
            line_dash="dash",
            line_color="orange",
            annotation_text="Lower Bound"
        )
        fig.add_hline(
            y=outlier_result['upper_bound'],
            line_dash="dash",
            line_color="orange",
            annotation_text="Upper Bound"
        )
    
    fig.update_layout(
        title=f"Outlier Detection: {column} ({outlier_result['method']})",
        xaxis_title="Index",
        yaxis_title=column,
        template='plotly_white',
        hovermode='closest'
    )
    
    return fig


def create_outlier_boxplot(
    df: pd.DataFrame,
    column: str,
    outlier_result: Dict
) -> go.Figure:
    """
    Create box plot highlighting detected outliers.
    
    Args:
        df: Input dataframe
        column: Column name
        outlier_result: Result from outlier detection function
        
    Returns:
        Plotly figure
    """
    data_clean = df[column].dropna()
    outlier_indices = outlier_result.get('outlier_indices', [])
    
    fig = go.Figure()
    
    # Add box plot
    fig.add_trace(go.Box(
        y=data_clean,
        name=column,
        boxmean='sd',
        marker_color='lightblue'
    ))
    
    # Add outlier points
    if len(outlier_indices) > 0:
        outlier_values = data_clean[data_clean.index.isin(outlier_indices)]
        fig.add_trace(go.Scatter(
            y=outlier_values,
            mode='markers',
            name='Detected Outliers',
            marker=dict(size=12, color='red', symbol='x', line=dict(width=2))
        ))
    
    fig.update_layout(
        title=f"Box Plot with Outliers: {column}",
        yaxis_title=column,
        template='plotly_white',
        showlegend=True
    )
    
    return fig


def create_outlier_detection_ui(df: pd.DataFrame) -> None:
    """Create UI for outlier detection."""
    
    st.header("🔍 Outlier Detection")
    st.info("Detect anomalies and outliers using multiple statistical and machine learning methods")
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    if len(numeric_cols) < 1:
        st.warning("Need at least 1 numeric column for outlier detection")
        return
    
    # Method selector
    method = st.radio(
        "Select Detection Method",
        ["IQR (Interquartile Range)", "Z-Score", "Isolation Forest", "Local Outlier Factor (LOF)"],
        horizontal=False,
        help="IQR: Simple, robust | Z-Score: Assumes normal distribution | Isolation Forest: ML-based | LOF: Density-based"
    )
    
    st.markdown("---")
    
    # IQR Method
    if method == "IQR (Interquartile Range)":
        st.markdown("### 📊 IQR Method")
        st.markdown("Detects outliers based on quartiles (robust to extreme values)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            column = st.selectbox("Select Column", numeric_cols)
        
        with col2:
            multiplier = st.slider(
                "IQR Multiplier",
                min_value=1.0,
                max_value=3.0,
                value=1.5,
                step=0.5,
                help="1.5 = standard outliers, 3.0 = extreme outliers"
            )
        
        if st.button("Detect Outliers", type="primary"):
            with st.spinner("Detecting outliers..."):
                result = detect_outliers_iqr(df[column], multiplier)
                
                if 'error' in result:
                    st.error(result['error'])
                    return
                
                # Display results
                st.markdown("#### 📋 Detection Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Outliers", result['n_outliers'])
                
                with col2:
                    st.metric("Percentage", f"{result['outlier_percentage']:.2f}%")
                
                with col3:
                    st.metric("Total Points", len(df[column].dropna()))
                
                # Statistics
                st.markdown("**Statistics:**")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Q1", f"{result['Q1']:.2f}")
                with col2:
                    st.metric("Q3", f"{result['Q3']:.2f}")
                with col3:
                    st.metric("IQR", f"{result['IQR']:.2f}")
                with col4:
                    st.metric("Multiplier", multiplier)
                
                st.write(f"**Lower Bound:** {result['lower_bound']:.2f}")
                st.write(f"**Upper Bound:** {result['upper_bound']:.2f}")
                
                # Visualizations
                st.markdown("#### 📈 Visualizations")
                
                tab1, tab2 = st.tabs(["Scatter Plot", "Box Plot"])
                
                with tab1:
                    fig = create_outlier_visualization(df, column, result)
                    st.plotly_chart(fig, use_container_width=True)
                
                with tab2:
                    fig = create_outlier_boxplot(df, column, result)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Outlier values
                if result['n_outliers'] > 0:
                    with st.expander("📋 View Outlier Values"):
                        outlier_df = pd.DataFrame({
                            'Index': result['outlier_indices'],
                            'Value': result['outlier_values']
                        })
                        st.dataframe(outlier_df, use_container_width=True, hide_index=True)
    
    # Z-Score Method
    elif method == "Z-Score":
        st.markdown("### 📊 Z-Score Method")
        st.markdown("Detects outliers based on standard deviations from mean")
        
        col1, col2 = st.columns(2)
        
        with col1:
            column = st.selectbox("Select Column", numeric_cols)
        
        with col2:
            threshold = st.slider(
                "Z-Score Threshold",
                min_value=2.0,
                max_value=4.0,
                value=3.0,
                step=0.5,
                help="Typical: 3.0 (99.7% of data), Conservative: 2.0 (95%)"
            )
        
        if st.button("Detect Outliers", type="primary"):
            with st.spinner("Detecting outliers..."):
                result = detect_outliers_zscore(df[column], threshold)
                
                if 'error' in result:
                    st.error(result['error'])
                    return
                
                # Display results
                st.markdown("#### 📋 Detection Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Outliers", result['n_outliers'])
                
                with col2:
                    st.metric("Percentage", f"{result['outlier_percentage']:.2f}%")
                
                with col3:
                    st.metric("Threshold", f"±{threshold}")
                
                # Statistics
                st.markdown("**Statistics:**")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Mean", f"{result['mean']:.2f}")
                with col2:
                    st.metric("Std Dev", f"{result['std']:.2f}")
                
                # Visualizations
                st.markdown("#### 📈 Visualizations")
                
                tab1, tab2 = st.tabs(["Scatter Plot", "Box Plot"])
                
                with tab1:
                    fig = create_outlier_visualization(df, column, result)
                    st.plotly_chart(fig, use_container_width=True)
                
                with tab2:
                    fig = create_outlier_boxplot(df, column, result)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Outlier values with Z-scores
                if result['n_outliers'] > 0:
                    with st.expander("📋 View Outlier Values"):
                        outlier_df = pd.DataFrame({
                            'Index': result['outlier_indices'],
                            'Value': result['outlier_values'],
                            'Z-Score': result['outlier_zscores']
                        })
                        st.dataframe(outlier_df, use_container_width=True, hide_index=True)
    
    # Isolation Forest
    elif method == "Isolation Forest":
        st.markdown("### 🌲 Isolation Forest")
        st.markdown("ML-based method that isolates anomalies (works with multiple features)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            selected_cols = st.multiselect(
                "Select Columns",
                numeric_cols,
                default=numeric_cols[:min(3, len(numeric_cols))],
                help="Select 1 or more columns for multivariate outlier detection"
            )
        
        with col2:
            contamination = st.slider(
                "Expected Outlier Proportion",
                min_value=0.01,
                max_value=0.5,
                value=0.1,
                step=0.01,
                help="Expected proportion of outliers in the data"
            )
        
        if selected_cols and st.button("Detect Outliers", type="primary"):
            with st.spinner("Training Isolation Forest..."):
                result = detect_outliers_isolation_forest(df, selected_cols, contamination)
                
                if 'error' in result:
                    st.error(result['error'])
                    return
                
                # Display results
                st.markdown("#### 📋 Detection Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Outliers", result['n_outliers'])
                
                with col2:
                    st.metric("Percentage", f"{result['outlier_percentage']:.2f}%")
                
                with col3:
                    st.metric("Features Used", result['n_features'])
                
                # Visualization (for single column)
                if len(selected_cols) == 1:
                    st.markdown("#### 📈 Visualization")
                    fig = create_outlier_visualization(df, selected_cols[0], result)
                    st.plotly_chart(fig, use_container_width=True)
                
                elif len(selected_cols) == 2:
                    st.markdown("#### 📈 2D Visualization")
                    
                    data = df[selected_cols].dropna()
                    is_outlier = data.index.isin(result['outlier_indices'])
                    
                    fig = go.Figure()
                    
                    # Normal points
                    fig.add_trace(go.Scatter(
                        x=data[~is_outlier][selected_cols[0]],
                        y=data[~is_outlier][selected_cols[1]],
                        mode='markers',
                        name='Normal',
                        marker=dict(size=6, color='blue', opacity=0.6)
                    ))
                    
                    # Outliers
                    if result['n_outliers'] > 0:
                        fig.add_trace(go.Scatter(
                            x=data[is_outlier][selected_cols[0]],
                            y=data[is_outlier][selected_cols[1]],
                            mode='markers',
                            name='Outliers',
                            marker=dict(size=10, color='red', symbol='x', line=dict(width=2))
                        ))
                    
                    fig.update_layout(
                        title="Isolation Forest Outlier Detection",
                        xaxis_title=selected_cols[0],
                        yaxis_title=selected_cols[1],
                        template='plotly_white'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                # Outlier indices
                if result['n_outliers'] > 0:
                    with st.expander("📋 View Outlier Indices"):
                        outlier_data = df.loc[result['outlier_indices'], selected_cols]
                        st.dataframe(outlier_data, use_container_width=True)
        
        elif not selected_cols:
            st.warning("⚠️ Please select at least one column")
    
    # Local Outlier Factor
    else:  # LOF
        st.markdown("### 🎯 Local Outlier Factor (LOF)")
        st.markdown("Density-based method that finds local anomalies")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            selected_cols = st.multiselect(
                "Select Columns",
                numeric_cols,
                default=numeric_cols[:min(3, len(numeric_cols))],
                help="Select 1 or more columns"
            )
        
        with col2:
            n_neighbors = st.slider(
                "Number of Neighbors",
                min_value=5,
                max_value=50,
                value=20,
                step=5,
                help="Number of neighbors to consider for density"
            )
        
        with col3:
            contamination = st.slider(
                "Expected Outlier Proportion",
                min_value=0.01,
                max_value=0.5,
                value=0.1,
                step=0.01
            )
        
        if selected_cols and st.button("Detect Outliers", type="primary"):
            with st.spinner("Computing Local Outlier Factors..."):
                result = detect_outliers_lof(df, selected_cols, n_neighbors, contamination)
                
                if 'error' in result:
                    st.error(result['error'])
                    return
                
                # Display results
                st.markdown("#### 📋 Detection Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Outliers", result['n_outliers'])
                
                with col2:
                    st.metric("Percentage", f"{result['outlier_percentage']:.2f}%")
                
                with col3:
                    st.metric("Neighbors", result['n_neighbors'])
                
                # Visualization (for single column)
                if len(selected_cols) == 1:
                    st.markdown("#### 📈 Visualization")
                    fig = create_outlier_visualization(df, selected_cols[0], result)
                    st.plotly_chart(fig, use_container_width=True)
                
                elif len(selected_cols) == 2:
                    st.markdown("#### 📈 2D Visualization")
                    
                    data = df[selected_cols].dropna()
                    is_outlier = data.index.isin(result['outlier_indices'])
                    
                    fig = go.Figure()
                    
                    # Normal points
                    fig.add_trace(go.Scatter(
                        x=data[~is_outlier][selected_cols[0]],
                        y=data[~is_outlier][selected_cols[1]],
                        mode='markers',
                        name='Normal',
                        marker=dict(size=6, color='blue', opacity=0.6)
                    ))
                    
                    # Outliers
                    if result['n_outliers'] > 0:
                        fig.add_trace(go.Scatter(
                            x=data[is_outlier][selected_cols[0]],
                            y=data[is_outlier][selected_cols[1]],
                            mode='markers',
                            name='Outliers',
                            marker=dict(size=10, color='red', symbol='x', line=dict(width=2))
                        ))
                    
                    fig.update_layout(
                        title="LOF Outlier Detection",
                        xaxis_title=selected_cols[0],
                        yaxis_title=selected_cols[1],
                        template='plotly_white'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                # Outlier indices
                if result['n_outliers'] > 0:
                    with st.expander("📋 View Outlier Indices"):
                        outlier_data = df.loc[result['outlier_indices'], selected_cols]
                        st.dataframe(outlier_data, use_container_width=True)
        
        elif not selected_cols:
            st.warning("⚠️ Please select at least one column")

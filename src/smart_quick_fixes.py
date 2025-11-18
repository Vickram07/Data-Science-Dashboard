"""Smart Quick Fix Actions for Data Quality Issues."""

import pandas as pd
import numpy as np
import streamlit as st
from typing import Dict, List, Any, Optional, Tuple
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler


class SmartQuickFixes:
    """Smart data quality fixes with preview and undo functionality."""
    
    def __init__(self):
        self.history = []  # Store history for undo functionality
        self.max_history = 10
    
    def create_quick_fixes_ui(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Create smart quick fix actions UI."""
        if df is None or df.empty:
            st.warning("No data available for quick fixes.")
            return df
        
        # Work with session state df directly
        if 'df' not in st.session_state:
            st.session_state.df = df
        
        df = st.session_state.df
        
        st.markdown("### 🔧 Smart Quick Fix Actions")
        st.markdown("Automatically detect and fix common data quality issues with preview and undo options.")
        
        # Data quality assessment
        quality_issues = self._assess_data_quality(df)
        
        if not any(quality_issues.values()):
            st.success("🎉 **Excellent!** Your data has no common quality issues detected.")
            st.info("💡 Your dataset appears to be clean and ready for analysis!")
            return df
        
        # Display detected issues
        st.markdown("#### 🔍 Detected Issues")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if quality_issues['missing_values']:
                st.warning(f"❓ **Missing Values**: {quality_issues['missing_count']} cells ({quality_issues['missing_percentage']:.1f}%)")
            
            if quality_issues['duplicates']:
                st.warning(f"🔄 **Duplicate Rows**: {quality_issues['duplicate_count']} rows ({quality_issues['duplicate_percentage']:.1f}%)")
        
        with col2:
            if quality_issues['outliers']:
                st.warning(f"📊 **Outliers Detected**: {quality_issues['outlier_count']} values in {quality_issues['outlier_columns']} columns")
            
            if quality_issues['inconsistent_types']:
                st.warning(f"🔤 **Type Issues**: {len(quality_issues['type_issues'])} columns with mixed types")
        
        st.markdown("---")
        
        # Quick fix actions
        st.markdown("#### ⚡ Quick Fix Actions")
        
        # Create tabs for different fix categories
        fix_tabs = st.tabs(["🧹 Missing Values", "🔄 Duplicates", "📊 Outliers", "🔤 Data Types", "↩️ Undo/History"])
        
        with fix_tabs[0]:
            df = self._create_missing_values_fixes(df, quality_issues)
        
        with fix_tabs[1]:
            df = self._create_duplicate_fixes(df, quality_issues)
        
        with fix_tabs[2]:
            df = self._create_outlier_fixes(df, quality_issues)
        
        with fix_tabs[3]:
            df = self._create_type_fixes(df, quality_issues)
        
        with fix_tabs[4]:
            df = self._create_undo_interface(df)
        
        return df
    
    def _assess_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Assess data quality and identify issues."""
        issues = {}
        
        # Missing values
        missing_count = df.isnull().sum().sum()
        issues['missing_values'] = missing_count > 0
        issues['missing_count'] = missing_count
        issues['missing_percentage'] = (missing_count / df.size) * 100
        
        # Duplicates
        duplicate_count = df.duplicated().sum()
        issues['duplicates'] = duplicate_count > 0
        issues['duplicate_count'] = duplicate_count
        issues['duplicate_percentage'] = (duplicate_count / len(df)) * 100
        
        # Outliers (for numeric columns)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_info = self._detect_outliers_iqr(df[numeric_cols])
        issues['outliers'] = outlier_info['total_outliers'] > 0
        issues['outlier_count'] = outlier_info['total_outliers']
        issues['outlier_columns'] = len(outlier_info['outlier_columns'])
        
        # Type consistency
        type_issues = self._detect_type_issues(df)
        issues['inconsistent_types'] = len(type_issues) > 0
        issues['type_issues'] = type_issues
        
        return issues
    
    def _create_missing_values_fixes(self, df: pd.DataFrame, quality_issues: Dict) -> pd.DataFrame:
        """Create missing values fix interface."""
        if not quality_issues['missing_values']:
            st.success("✅ No missing values detected!")
            return df
        
        st.markdown("**🔍 Missing Values Analysis**")
        
        # Show missing values by column
        missing_by_col = df.isnull().sum()
        missing_cols = missing_by_col[missing_by_col > 0]
        
        if len(missing_cols) > 0:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**📊 Missing Values by Column:**")
                for col, count in missing_cols.items():
                    percentage = (count / len(df)) * 100
                    st.caption(f"• **{col}**: {count} ({percentage:.1f}%)")
            
            with col2:
                # Missing values heatmap (text representation)
                st.markdown("**🔥 Missing Pattern:**")
                if len(missing_cols) <= 5:  # Only show for manageable number of columns
                    pattern_sample = df[missing_cols.index].head(10).isnull()
                    st.dataframe(pattern_sample.replace({True: "❌", False: "✅"}), use_container_width=True)
        
        st.markdown("---")
        
        # Fix options in a form to prevent auto-refresh
        st.markdown("**🔧 Fix Options:**")
        
        with st.form(key="missing_values_form"):
            fix_method = st.radio(
                "Choose fixing method:",
                [
                    "🗑️ Remove rows with missing values",
                    "📊 Fill with statistical values (mean/median/mode)",
                    "🔄 Forward/backward fill",
                    "🤖 Smart imputation (KNN)",
                    "📋 Fill with custom value"
                ],
                help="Select how to handle missing values"
            )
            
            # Method-specific options
            strategy = "median"
            categorical_strategy = "mode"
            fill_value = "Unknown"
            fill_direction = "forward"
            n_neighbors = 5
            custom_value = "0"
            
            if fix_method == "📊 Fill with statistical values (mean/median/mode)":
                strategy = st.selectbox(
                    "Strategy for numeric columns:",
                    ["mean", "median"],
                    help="Mean is sensitive to outliers, median is more robust"
                )
                categorical_strategy = st.selectbox(
                    "Strategy for categorical columns:",
                    ["mode", "constant"],
                    help="Mode uses most frequent value, constant uses a fixed value"
                )
                
                if categorical_strategy == "constant":
                    fill_value = st.text_input("Fill value for categorical:", "Unknown")
            
            elif fix_method == "🔄 Forward/backward fill":
                fill_direction = st.selectbox(
                    "Fill direction:",
                    ["forward", "backward", "both"],
                    help="Forward uses previous value, backward uses next value"
                )
            
            elif fix_method == "🤖 Smart imputation (KNN)":
                n_neighbors = st.slider("Number of neighbors:", 3, 10, 5, help="More neighbors = smoother imputation")
            
            elif fix_method == "📋 Fill with custom value":
                custom_value = st.text_input("Custom fill value:", "0")
            
            # Submit button inside form
            col1, col2 = st.columns(2)
            with col1:
                preview_button = st.form_submit_button("👁️ Preview Changes", use_container_width=True)
            with col2:
                apply_button = st.form_submit_button("✅ Apply Fix", type="primary", use_container_width=True)
        
        # Handle preview
        if preview_button:
            # Collect parameters
            params = {}
            if fix_method == "📊 Fill with statistical values (mean/median/mode)":
                params['strategy'] = strategy
                params['categorical_strategy'] = categorical_strategy
                if categorical_strategy == "constant":
                    params['fill_value'] = fill_value
            elif fix_method == "🔄 Forward/backward fill":
                params['fill_direction'] = fill_direction
            elif fix_method == "🤖 Smart imputation (KNN)":
                params['n_neighbors'] = n_neighbors
            elif fix_method == "📋 Fill with custom value":
                params['custom_value'] = custom_value
            
            preview_df = self._apply_missing_fix(df.copy(), fix_method, params)
            
            st.markdown("**📋 Preview (first 10 rows):**")
            # Show before/after comparison
            comparison_cols = missing_cols.index[:3]  # Show up to 3 columns
            if len(comparison_cols) > 0:
                flat_df = pd.concat([
                    pd.DataFrame({f"{col}_before": df[col].head(10), f"{col}_after": preview_df[col].head(10)})
                    for col in comparison_cols
                ], axis=1)
                
                st.dataframe(flat_df, use_container_width=True)
            
            # Show impact
            original_missing = df.isnull().sum().sum()
            new_missing = preview_df.isnull().sum().sum()
            st.info(f"📊 **Impact**: Missing values: {original_missing} → {new_missing}")
        
        # Handle apply
        if apply_button:
            # Save to history
            self._save_to_history(df.copy(), f"Missing values fix: {fix_method}")
            
            # Collect parameters
            params = {}
            if fix_method == "📊 Fill with statistical values (mean/median/mode)":
                params['strategy'] = strategy
                params['categorical_strategy'] = categorical_strategy
                if categorical_strategy == "constant":
                    params['fill_value'] = fill_value
            elif fix_method == "🔄 Forward/backward fill":
                params['fill_direction'] = fill_direction
            elif fix_method == "🤖 Smart imputation (KNN)":
                params['n_neighbors'] = n_neighbors
            elif fix_method == "📋 Fill with custom value":
                params['custom_value'] = custom_value
            
            # Apply fix
            fixed_df = self._apply_missing_fix(df.copy(), fix_method, params)
            
            # Update session state
            st.session_state.df = fixed_df
            
            original_missing = df.isnull().sum().sum()
            new_missing = fixed_df.isnull().sum().sum()
            
            st.success(f"✅ **Applied!** Missing values reduced from {original_missing} to {new_missing}")
            st.rerun()
        
        return st.session_state.df
    
    def _create_duplicate_fixes(self, df: pd.DataFrame, quality_issues: Dict) -> pd.DataFrame:
        """Create duplicate removal interface."""
        if not quality_issues['duplicates']:
            st.success("✅ No duplicate rows detected!")
            return df
        
        st.markdown("**🔍 Duplicate Analysis**")
        
        # Show duplicate info
        duplicate_count = quality_issues['duplicate_count']
        st.warning(f"Found {duplicate_count} duplicate rows ({quality_issues['duplicate_percentage']:.1f}% of data)")
        
        # Show sample duplicates
        duplicates = df[df.duplicated(keep=False)].head(10)
        if len(duplicates) > 0:
            st.markdown("**📋 Sample Duplicate Rows:**")
            st.dataframe(duplicates, use_container_width=True)
        
        # Removal options
        st.markdown("**🔧 Removal Options:**")
        
        keep_option = st.radio(
            "Which duplicates to keep:",
            ["first", "last", "none"],
            format_func=lambda x: {
                "first": "🥇 Keep first occurrence",
                "last": "🥉 Keep last occurrence", 
                "none": "🗑️ Remove all duplicates"
            }[x],
            help="Choose which duplicate to keep when found"
        )
        
        # Subset selection
        use_subset = st.checkbox("🎯 Check duplicates only in specific columns", help="Only consider certain columns for duplicate detection")
        
        if use_subset:
            subset_cols = st.multiselect(
                "Select columns to check:",
                df.columns.tolist(),
                default=df.columns.tolist()[:3],
                help="Duplicates will be detected based only on these columns"
            )
        else:
            subset_cols = None
        
        # Preview and apply
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("👁️ Preview Removal", key="preview_duplicates"):
                if keep_option == "none":
                    preview_df = df.drop_duplicates(subset=subset_cols, keep=False)
                else:
                    preview_df = df.drop_duplicates(subset=subset_cols, keep=keep_option)
                
                removed_count = len(df) - len(preview_df)
                st.info(f"📊 **Impact**: Will remove {removed_count} rows ({(removed_count/len(df))*100:.1f}%)")
                st.metric("Rows after removal", f"{len(preview_df):,}")
        
        with col2:
            if st.button("✅ Remove Duplicates", key="apply_duplicates", type="primary"):
                # Save to history
                self._save_to_history(df.copy(), f"Duplicate removal: keep={keep_option}")
                
                # Apply removal
                if keep_option == "none":
                    fixed_df = df.drop_duplicates(subset=subset_cols, keep=False).copy()
                else:
                    fixed_df = df.drop_duplicates(subset=subset_cols, keep=keep_option).copy()
                
                # Update session state
                st.session_state.df = fixed_df
                
                removed_count = len(df) - len(fixed_df)
                st.success(f"✅ **Removed {removed_count} duplicate rows!**")
                st.rerun()
        
        return st.session_state.df
    
    def _create_outlier_fixes(self, df: pd.DataFrame, quality_issues: Dict) -> pd.DataFrame:
        """Create outlier detection and removal interface."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            st.info("ℹ️ No numeric columns found for outlier detection.")
            return df
        
        if not quality_issues['outliers']:
            st.success("✅ No outliers detected using IQR method!")
        
        st.markdown("**🔍 Outlier Detection**")
        
        # Detection method
        detection_method = st.selectbox(
            "Detection method:",
            ["IQR (Interquartile Range)", "Z-Score", "Modified Z-Score"],
            help="Different methods for detecting outliers"
        )
        
        # Method-specific parameters
        if detection_method == "IQR (Interquartile Range)":
            iqr_multiplier = st.slider("IQR multiplier:", 1.0, 3.0, 1.5, 0.1, help="Higher = less sensitive")
        elif detection_method == "Z-Score":
            z_threshold = st.slider("Z-score threshold:", 2.0, 4.0, 3.0, 0.1, help="Higher = less sensitive")
        else:  # Modified Z-Score
            modified_z_threshold = st.slider("Modified Z-score threshold:", 2.0, 4.0, 3.5, 0.1, help="Higher = less sensitive")
        
        # Column selection
        selected_cols = st.multiselect(
            "Select columns to check:",
            numeric_cols.tolist(),
            default=numeric_cols.tolist(),
            help="Choose which numeric columns to analyze for outliers"
        )
        
        if not selected_cols:
            st.warning("Please select at least one column.")
            return df
        
        # Detect outliers
        outlier_info = self._detect_outliers_advanced(df[selected_cols], detection_method, locals())
        
        if outlier_info['total_outliers'] > 0:
            st.warning(f"🚨 Found {outlier_info['total_outliers']} outliers in {len(outlier_info['outlier_columns'])} columns")
            
            # Show outliers by column
            with st.expander("📊 Outliers by Column"):
                for col, info in outlier_info['outliers'].items():
                    if info['count'] > 0:
                        st.markdown(f"**{col}**: {info['count']} outliers ({info['percentage']:.1f}%)")
                        
                        # Show outlier values
                        outlier_values = info['values'][:10]  # Show first 10
                        st.caption(f"Sample values: {', '.join(map(str, outlier_values))}")
        else:
            st.success("✅ No outliers detected with current settings!")
            return df
        
        # Fix options
        st.markdown("**🔧 Fix Options:**")
        
        fix_method = st.radio(
            "Choose fixing method:",
            [
                "🗑️ Remove rows with outliers",
                "📊 Cap outliers (winsorization)",
                "🔄 Replace with median/mean",
                "📋 Mark as missing (for later imputation)"
            ],
            help="Select how to handle outliers"
        )
        
        # Method-specific options
        if fix_method == "📊 Cap outliers (winsorization)":
            cap_method = st.selectbox("Capping method:", ["percentile", "iqr"], help="Percentile uses 5th/95th percentiles, IQR uses Q1/Q3 bounds")
        elif fix_method == "🔄 Replace with median/mean":
            replace_method = st.selectbox("Replace with:", ["median", "mean"], help="Median is more robust to outliers")
        
        # Preview and apply
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("👁️ Preview Changes", key="preview_outliers"):
                preview_df = self._apply_outlier_fix(df.copy(), selected_cols, outlier_info, fix_method, locals())
                
                if fix_method == "🗑️ Remove rows with outliers":
                    removed_rows = len(df) - len(preview_df)
                    st.info(f"📊 **Impact**: Will remove {removed_rows} rows ({(removed_rows/len(df))*100:.1f}%)")
                else:
                    st.info(f"📊 **Impact**: Will modify {outlier_info['total_outliers']} outlier values")
        
        with col2:
            if st.button("✅ Apply Fix", key="apply_outliers", type="primary"):
                # Save to history
                self._save_to_history(df.copy(), f"Outlier fix: {fix_method}")
                
                # Collect parameters
                params = {}
                if fix_method == "📊 Cap outliers (winsorization)":
                    params['cap_method'] = cap_method
                elif fix_method == "🔄 Replace with median/mean":
                    params['replace_method'] = replace_method
                
                # Apply fix
                fixed_df = self._apply_outlier_fix(df.copy(), selected_cols, outlier_info, fix_method, params)
                
                # Update session state
                st.session_state.df = fixed_df
                
                if fix_method == "🗑️ Remove rows with outliers":
                    removed_rows = len(df) - len(fixed_df)
                    st.success(f"✅ **Removed {removed_rows} rows with outliers!**")
                else:
                    st.success(f"✅ **Fixed {outlier_info['total_outliers']} outlier values!**")
                st.rerun()
        
        return st.session_state.df
    
    def _create_type_fixes(self, df: pd.DataFrame, quality_issues: Dict) -> pd.DataFrame:
        """Create data type fixing interface."""
        if not quality_issues['inconsistent_types']:
            st.success("✅ No data type issues detected!")
            return df
        
        st.markdown("**🔍 Data Type Analysis**")
        
        type_issues = quality_issues['type_issues']
        
        for col, issue in type_issues.items():
            st.warning(f"**{col}**: {issue['description']}")
            
            # Show sample problematic values
            if 'sample_values' in issue:
                st.caption(f"Sample values: {', '.join(map(str, issue['sample_values'][:5]))}")
        
        # Auto-fix suggestions
        st.markdown("**🤖 Auto-Fix Suggestions:**")
        
        for col, issue in type_issues.items():
            with st.expander(f"Fix {col}"):
                if issue['type'] == 'mixed_numeric':
                    st.info("💡 **Suggestion**: Convert to numeric, invalid values will become NaN")
                    if st.button(f"Convert {col} to numeric", key=f"fix_numeric_{col}"):
                        self._save_to_history(df, f"Convert {col} to numeric")
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                        st.session_state.df = df
                        st.success(f"✅ Converted {col} to numeric!")
                        st.rerun()
                
                elif issue['type'] == 'mixed_datetime':
                    st.info("💡 **Suggestion**: Convert to datetime, invalid values will become NaT")
                    if st.button(f"Convert {col} to datetime", key=f"fix_datetime_{col}"):
                        self._save_to_history(df, f"Convert {col} to datetime")
                        df[col] = pd.to_datetime(df[col], errors='coerce')
                        st.session_state.df = df
                        st.success(f"✅ Converted {col} to datetime!")
                        st.rerun()
                
                elif issue['type'] == 'should_be_categorical':
                    st.info("💡 **Suggestion**: Convert to categorical to save memory")
                    if st.button(f"Convert {col} to categorical", key=f"fix_categorical_{col}"):
                        self._save_to_history(df, f"Convert {col} to categorical")
                        df[col] = df[col].astype('category')
                        st.session_state.df = df
                        st.success(f"✅ Converted {col} to categorical!")
                        st.rerun()
        
        return st.session_state.df
    
    def _create_undo_interface(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create undo/redo interface."""
        st.markdown("**↩️ Undo/Redo History**")
        
        if not self.history:
            st.info("No changes made yet. History will appear here after you apply fixes.")
            return df
        
        st.markdown(f"**📚 History ({len(self.history)} changes):**")
        
        # Show history
        for i, entry in enumerate(reversed(self.history)):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.caption(f"{len(self.history)-i}. {entry['description']} ({entry['timestamp']})")
            with col2:
                if st.button("↩️ Undo", key=f"undo_{i}"):
                    # Restore from history
                    restored_df = entry['dataframe'].copy()
                    st.session_state.df = restored_df
                    
                    # Remove this and later entries from history
                    self.history = self.history[:len(self.history)-i-1]
                    
                    st.success(f"✅ Undone: {entry['description']}")
                    st.rerun()
        
        # Clear history button
        if st.button("🗑️ Clear History", type="secondary"):
            self.history = []
            st.success("✅ History cleared!")
            st.rerun()
        
        return st.session_state.df
    
    def _save_to_history(self, df: pd.DataFrame, description: str):
        """Save current state to history."""
        import datetime
        
        entry = {
            'dataframe': df.copy(),
            'description': description,
            'timestamp': datetime.datetime.now().strftime("%H:%M:%S")
        }
        
        self.history.append(entry)
        
        # Keep only last N entries
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
    
    def _detect_outliers_iqr(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect outliers using IQR method."""
        outliers = {}
        total_outliers = 0
        outlier_columns = []
        
        for col in df.columns:
            if df[col].dtype in ['int64', 'float64']:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
                outlier_count = outlier_mask.sum()
                
                if outlier_count > 0:
                    outliers[col] = {
                        'count': outlier_count,
                        'percentage': (outlier_count / len(df)) * 100,
                        'values': df[col][outlier_mask].tolist()
                    }
                    total_outliers += outlier_count
                    outlier_columns.append(col)
        
        return {
            'outliers': outliers,
            'total_outliers': total_outliers,
            'outlier_columns': outlier_columns
        }
    
    def _detect_outliers_advanced(self, df: pd.DataFrame, method: str, params: Dict) -> Dict[str, Any]:
        """Detect outliers using advanced methods."""
        outliers = {}
        total_outliers = 0
        outlier_columns = []
        
        for col in df.columns:
            if df[col].dtype in ['int64', 'float64']:
                outlier_mask = pd.Series([False] * len(df), index=df.index)
                
                if method == "IQR (Interquartile Range)":
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    multiplier = params.get('iqr_multiplier', 1.5)
                    lower_bound = Q1 - multiplier * IQR
                    upper_bound = Q3 + multiplier * IQR
                    outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
                
                elif method == "Z-Score":
                    z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                    threshold = params.get('z_threshold', 3.0)
                    outlier_mask = z_scores > threshold
                
                elif method == "Modified Z-Score":
                    median = df[col].median()
                    mad = np.median(np.abs(df[col] - median))
                    modified_z_scores = 0.6745 * (df[col] - median) / mad
                    threshold = params.get('modified_z_threshold', 3.5)
                    outlier_mask = np.abs(modified_z_scores) > threshold
                
                outlier_count = outlier_mask.sum()
                
                if outlier_count > 0:
                    outliers[col] = {
                        'count': outlier_count,
                        'percentage': (outlier_count / len(df)) * 100,
                        'values': df[col][outlier_mask].tolist()
                    }
                    total_outliers += outlier_count
                    outlier_columns.append(col)
        
        return {
            'outliers': outliers,
            'total_outliers': total_outliers,
            'outlier_columns': outlier_columns
        }
    
    def _detect_type_issues(self, df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Detect data type inconsistencies."""
        issues = {}
        
        for col in df.columns:
            # Check for mixed numeric/string
            if df[col].dtype == 'object':
                # Try to convert to numeric
                numeric_convertible = pd.to_numeric(df[col], errors='coerce')
                if not numeric_convertible.isna().all() and numeric_convertible.isna().sum() < len(df) * 0.5:
                    issues[col] = {
                        'type': 'mixed_numeric',
                        'description': 'Contains numeric values stored as text',
                        'sample_values': df[col].dropna().head(5).tolist()
                    }
                
                # Check for datetime
                try:
                    datetime_convertible = pd.to_datetime(df[col], errors='coerce')
                    if not datetime_convertible.isna().all() and datetime_convertible.isna().sum() < len(df) * 0.5:
                        issues[col] = {
                            'type': 'mixed_datetime',
                            'description': 'Contains datetime values stored as text',
                            'sample_values': df[col].dropna().head(5).tolist()
                        }
                except:
                    pass
                
                # Check if should be categorical
                unique_ratio = df[col].nunique() / len(df)
                if unique_ratio < 0.1 and df[col].nunique() > 1:  # Less than 10% unique values
                    issues[col] = {
                        'type': 'should_be_categorical',
                        'description': f'Low cardinality ({df[col].nunique()} unique values), consider categorical',
                        'sample_values': df[col].value_counts().head(5).index.tolist()
                    }
        
        return issues
    
    def _apply_missing_fix(self, df: pd.DataFrame, method: str, params: Dict) -> pd.DataFrame:
        """Apply missing value fix."""
        if method == "🗑️ Remove rows with missing values":
            return df.dropna()
        
        elif method == "📊 Fill with statistical values (mean/median/mode)":
            strategy = params.get('strategy', 'mean')
            categorical_strategy = params.get('categorical_strategy', 'mode')
            
            # Numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                if strategy == 'mean':
                    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
                else:  # median
                    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
            
            # Categorical columns
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns
            if len(categorical_cols) > 0:
                if categorical_strategy == 'mode':
                    for col in categorical_cols:
                        mode_value = df[col].mode()
                        if len(mode_value) > 0:
                            df[col] = df[col].fillna(mode_value[0])
                else:  # constant
                    fill_value = params.get('fill_value', 'Unknown')
                    df[categorical_cols] = df[categorical_cols].fillna(fill_value)
        
        elif method == "🔄 Forward/backward fill":
            direction = params.get('fill_direction', 'forward')
            if direction == 'forward':
                df = df.ffill()
            elif direction == 'backward':
                df = df.bfill()
            else:  # both
                df = df.ffill().bfill()
        
        elif method == "🤖 Smart imputation (KNN)":
            n_neighbors = params.get('n_neighbors', 5)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            if len(numeric_cols) > 0:
                imputer = KNNImputer(n_neighbors=n_neighbors)
                df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
        
        elif method == "📋 Fill with custom value":
            custom_value = params.get('custom_value', '0')
            df = df.fillna(custom_value)
        
        return df
    
    def _apply_outlier_fix(self, df: pd.DataFrame, selected_cols: List[str], outlier_info: Dict, method: str, params: Dict) -> pd.DataFrame:
        """Apply outlier fix."""
        if method == "🗑️ Remove rows with outliers":
            # Create mask for rows with any outliers
            outlier_mask = pd.Series([False] * len(df), index=df.index)
            
            for col in selected_cols:
                if col in outlier_info['outliers']:
                    col_outliers = outlier_info['outliers'][col]['values']
                    outlier_mask |= df[col].isin(col_outliers)
            
            return df[~outlier_mask]
        
        elif method == "📊 Cap outliers (winsorization)":
            cap_method = params.get('cap_method', 'percentile')
            
            for col in selected_cols:
                if cap_method == 'percentile':
                    lower_cap = df[col].quantile(0.05)
                    upper_cap = df[col].quantile(0.95)
                else:  # iqr
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_cap = Q1 - 1.5 * IQR
                    upper_cap = Q3 + 1.5 * IQR
                
                df[col] = df[col].clip(lower=lower_cap, upper=upper_cap)
        
        elif method == "🔄 Replace with median/mean":
            replace_method = params.get('replace_method', 'median')
            
            for col in selected_cols:
                if col in outlier_info['outliers']:
                    outlier_values = outlier_info['outliers'][col]['values']
                    outlier_mask = df[col].isin(outlier_values)
                    
                    if replace_method == 'median':
                        replacement = df[col].median()
                    else:  # mean
                        replacement = df[col].mean()
                    
                    df.loc[outlier_mask, col] = replacement
        
        elif method == "📋 Mark as missing (for later imputation)":
            for col in selected_cols:
                if col in outlier_info['outliers']:
                    outlier_values = outlier_info['outliers'][col]['values']
                    outlier_mask = df[col].isin(outlier_values)
                    df.loc[outlier_mask, col] = np.nan
        
        return df


def create_smart_quick_fixes_ui(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Create smart quick fixes UI."""
    # Initialize fixes instance in session state to persist history
    if 'quick_fixes_instance' not in st.session_state:
        st.session_state.quick_fixes_instance = SmartQuickFixes()
    
    fixes = st.session_state.quick_fixes_instance
    return fixes.create_quick_fixes_ui(df)
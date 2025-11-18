"""
Professional Data Science Dashboard

A comprehensive data science platform with 65+ ML models, 
50+ visualizations, and smart data quality tools.

Author: Vickram
GitHub: https://github.com/Vickram07
LinkedIn: https://linkedin.com/in/vickramv
"""

import streamlit as st
import pandas as pd
import numpy as np
from src.data import (
    load_csv,
    load_sample_dataset,
    get_dataset_info,
    detect_column_types,
    get_missing_value_summary,
    drop_na_rows,
    fill_na,
    apply_filters,
    export_to_csv,
)
from src.viz import (
    create_histogram,
    create_boxplot,
    create_scatter,
    create_line_chart,
    create_bar_chart,
    create_correlation_heatmap,
    generate_insights,
)
from src.ml import (
    prepare_ml_data,
    train_linear_regression,
    get_feature_importance,
    create_residual_plot,
    export_model_report,
)
from src.eda_dashboard import (
    create_eda_dashboard_ui,
    create_quick_eda_dashboard,
    create_linked_brushing_dashboard,
    create_recommended_dashboard,
    create_summary_cards_dashboard,
)

# NEW: Advanced ML System
try:
    from src.ml_models_registry import get_models_by_task, get_model_info
    from src.ml_trainer import MLTrainer
    from src.ml_automl import AutoML
    from src.ml_feature_engineering import FeatureEngineer
    from src.ml_evaluation import ModelEvaluator
    ML_ADVANCED_AVAILABLE = True
except ImportError:
    ML_ADVANCED_AVAILABLE = False

# NEW: AI Features (Phase 4)
try:
    from src.ai_insights import AIInsightsEngine
    from src.smart_profiling import SmartDataProfiler
    from src.report_generator import ReportGenerator
    AI_FEATURES_AVAILABLE = True
except ImportError:
    AI_FEATURES_AVAILABLE = False


def init_session_state():
    """Initialize session state variables."""
    if "df" not in st.session_state:
        st.session_state.df = None
    if "original_df" not in st.session_state:
        st.session_state.original_df = None
    if "filters" not in st.session_state:
        st.session_state.filters = {"numeric": {}, "categorical": {}, "datetime": {}}
    if "ml_enabled" not in st.session_state:
        st.session_state.ml_enabled = False
    if "ml_results" not in st.session_state:
        st.session_state.ml_results = None


def render_sidebar():
    """Render sidebar with enhanced upload and controls."""
    st.sidebar.header("📁 Data Upload")
    
    # Enhanced file upload section
    upload_mode = st.sidebar.radio(
        "Choose upload method:",
        ["📁 Upload File", "🎲 Sample Gallery"],
        help="Upload your own file or choose from sample datasets"
    )
    
    if upload_mode == "📁 Upload File":
        from src.file_loaders import create_file_upload_ui
        
        # Use enhanced file uploader in sidebar
        with st.sidebar:
            st.markdown("**📤 Enhanced File Upload**")
            
            uploaded_file = st.file_uploader(
                "Choose a file",
                type=['csv', 'txt', 'xlsx', 'xls', 'xlsm', 'xlsb', 'json', 'parquet', 'pq'],
                help="Drag and drop or click to browse"
            )
            
            if uploaded_file is not None:
                from src.file_loaders import FileLoader
                
                file_format = FileLoader.detect_format(uploaded_file.name)
                
                # Enhanced file info
                st.success(f"📄 **{uploaded_file.name[:15]}...**" if len(uploaded_file.name) > 15 else f"📄 **{uploaded_file.name}**")
                st.caption(f"Format: {file_format.upper()} • Size: {uploaded_file.size:,} bytes")
                
                # Format-specific options
                load_options = {}
                
                if file_format == 'excel':
                    try:
                        excel_file = pd.ExcelFile(uploaded_file)
                        sheet_names = excel_file.sheet_names
                        if len(sheet_names) > 1:
                            selected_sheet = st.selectbox("Select Sheet", sheet_names)
                            load_options['sheet_name'] = selected_sheet
                    except:
                        pass
                
                if st.button("🚀 Load File", type="primary", use_container_width=True):
                    with st.spinner(f"Loading {file_format.upper()}..."):
                        try:
                            df, metadata = FileLoader.load_file(uploaded_file, file_format, **load_options)
                            st.session_state.df = df
                            st.session_state.original_df = df.copy()
                            st.session_state.file_metadata = {
                                'filename': uploaded_file.name,
                                'format': file_format,
                                'size_bytes': uploaded_file.size,
                                **metadata
                            }
                            st.success(f"✅ Loaded {len(df):,} rows!")
                            st.balloons()
                        except Exception as e:
                            st.error(f"❌ Error: {str(e)}")
    
    else:  # Sample Gallery
        with st.sidebar:
            st.markdown("**🎲 Quick Sample Datasets**")
            
            # Quick sample buttons
            if st.button("🌸 Iris Flowers", use_container_width=True, help="Classic ML dataset - 150 rows"):
                from src.sample_datasets import SampleDatasetGallery
                gallery = SampleDatasetGallery()
                df = gallery.generate_sample_data('iris')
                st.session_state.df = df
                st.session_state.original_df = df.copy()
                st.session_state.file_metadata = {'filename': 'iris.csv', 'format': 'sample', 'source': 'gallery'}
                st.success("✅ Loaded Iris dataset!")
                st.balloons()
            
            if st.button("🏠 Housing Prices", use_container_width=True, help="Regression dataset - 506 rows"):
                from src.sample_datasets import SampleDatasetGallery
                gallery = SampleDatasetGallery()
                df = gallery.generate_sample_data('housing')
                st.session_state.df = df
                st.session_state.original_df = df.copy()
                st.session_state.file_metadata = {'filename': 'housing.csv', 'format': 'sample', 'source': 'gallery'}
                st.success("✅ Loaded Housing dataset!")
                st.balloons()
            
            if st.button("🚢 Titanic Survival", use_container_width=True, help="Classification with missing data - 891 rows"):
                from src.sample_datasets import SampleDatasetGallery
                gallery = SampleDatasetGallery()
                df = gallery.generate_sample_data('titanic')
                st.session_state.df = df
                st.session_state.original_df = df.copy()
                st.session_state.file_metadata = {'filename': 'titanic.csv', 'format': 'sample', 'source': 'gallery'}
                st.success("✅ Loaded Titanic dataset!")
                st.balloons()
            
            st.info("💡 **Tip**: Go to Upload tab for full gallery with more datasets!")

    # Data cleaning controls
    if st.session_state.df is not None:
        st.sidebar.markdown("---")
        st.sidebar.header("🧹 Data Cleaning")

        if st.sidebar.button("Drop NA Rows"):
            original_len = len(st.session_state.df)
            st.session_state.df = drop_na_rows(st.session_state.df)
            new_len = len(st.session_state.df)
            st.sidebar.success(f"Removed {original_len - new_len} rows")

        fill_strategy = st.sidebar.selectbox(
            "Fill NA Strategy", ["mean", "median", "mode"]
        )

        if st.sidebar.button("Fill Missing Values"):
            st.session_state.df = fill_na(st.session_state.df, strategy=fill_strategy)
            st.sidebar.success(f"Filled using {fill_strategy}")

        if st.sidebar.button("Reset to Original"):
            st.session_state.df = st.session_state.original_df.copy()
            st.sidebar.success("Reset complete")


def render_home_tab():
    """Enhanced home tab with welcome experience."""
    # Hero section
    st.title("🚀 Welcome to Your Data Science Lab")
    st.markdown("### Transform your data into actionable insights with advanced analytics and machine learning")
    st.markdown("")
    
    # Interactive tutorial
    with st.expander("📖 Interactive Tutorial - Click to expand", expanded=True):
        st.markdown("### 🎓 Learn How to Use This Dashboard")
        
        tutorial_step = st.radio(
            "Choose a topic:",
            ["Getting Started", "Upload Data", "Explore Data", "Create Charts", "Train Models"],
            horizontal=True
        )
        
        if tutorial_step == "Getting Started":
            st.markdown("""
            **Welcome! Here's how to get started:**
            
            1. **📁 Load Data** - Click "Load Sample Dataset" in the sidebar to try it out
            2. **🔍 Explore** - Navigate through the tabs to discover features
            3. **📊 Analyze** - Create visualizations and train ML models
            
            💡 **Tip:** Start with the sample dataset to learn the features!
            """)
        
        elif tutorial_step == "Upload Data":
            st.markdown("""
            **📊 How to Upload Your Data:**
            
            1. Go to the **sidebar** on the left
            2. Click **"Browse files"** to upload your CSV
            3. Or click **"Load Sample Dataset"** to try with example data
            4. Your data will appear in the **Upload** tab
            
            **Data Cleaning Tools:**
            - Drop rows with missing values
            - Fill missing values (mean/median/mode)
            - Reset to original data
            """)
        
        elif tutorial_step == "Explore Data":
            st.markdown("""
            **🔍 Exploring Your Data:**
            
            1. Go to the **Upload** tab to see your data
            2. Check the **metrics** (rows, columns, missing values)
            3. Use the **slider** to preview more/fewer rows
            4. Expand **"Column Details"** to see data types
            5. Go to **EDA** tab and click **"Generate Insights"**
            
            💡 **Tip:** Understanding your data is the first step to good analysis!
            """)
        
        elif tutorial_step == "Create Charts":
            st.markdown("""
            **📈 Creating Visualizations:**
            
            1. Go to the **Visualize** tab
            2. Choose a **chart type** from the dropdown
            3. Select your **columns** (X-axis, Y-axis, etc.)
            4. Adjust **settings** (like number of bins)
            5. Click **"Generate Chart"**
            
            **Available Charts:**
            - Histogram, Boxplot, Scatter, Line, Bar, Correlation Heatmap
            
            💡 **Tip:** Hover over charts to see values and use zoom/pan!
            """)
        
        elif tutorial_step == "Train Models":
            st.markdown("""
            **🤖 Training ML Models:**
            
            1. Go to the **ML Lab** tab
            2. Select your **target variable** (what to predict)
            3. Select **feature variables** (predictors)
            4. Click **"Train Model"**
            5. View **performance metrics** (R², RMSE, MAE)
            6. Download the **model report**
            
            **Requirements:**
            - At least 2 numeric columns
            - No missing values (clean data first)
            
            💡 **Tip:** More features = better predictions (usually)!
            """)
    
    st.markdown("---")
    
    # Feature showcase
    st.markdown("### ✨ Key Features")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("📊 **Data Upload & Quality**\n\nUpload CSV files with automatic quality assessment and smart cleaning suggestions")
    with col2:
        st.info("📈 **Advanced Visualizations**\n\nCreate interactive charts including histograms, scatter plots, and correlation heatmaps")
    with col3:
        st.info("🤖 **Machine Learning Lab**\n\nTrain regression models with automatic feature selection and performance metrics")
    
    st.markdown("---")
    
    # Capabilities metrics
    st.markdown("### 📈 Dashboard Capabilities")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🤖 ML Models", "5+", help="Linear Regression and more")
    with col2:
        st.metric("📊 Chart Types", "6+", help="Histogram, Scatter, Heatmap, etc.")
    with col3:
        st.metric("📁 File Formats", "CSV", help="More formats coming soon")
    with col4:
        st.metric("🎨 Themes", "Light/Dark", help="Automatic theme support")
    
    st.markdown("---")
    
    # Quick start wizard
    st.markdown("### 🚀 Quick Start Wizard")
    
    wizard_col1, wizard_col2 = st.columns([2, 1])
    
    with wizard_col1:
        st.markdown("**Choose your path:**")
        
        wizard_choice = st.radio(
            "What do you want to do?",
            ["I have my own data", "I want to try with sample data", "I want to learn first"],
            label_visibility="collapsed"
        )
        
        if wizard_choice == "I have my own data":
            st.success("✅ Great! Follow these steps:")
            st.markdown("""
            1. Look at the **sidebar** on the left
            2. Click **"Browse files"** 
            3. Select your CSV file
            4. Click **"Load Uploaded File"**
            5. Go to the **Upload** tab to see your data
            """)
            st.info("💡 Make sure your file is in CSV format!")
        
        elif wizard_choice == "I want to try with sample data":
            st.success("✅ Perfect for learning!")
            st.markdown("Click the button below to load sample data:")
            if st.button("🎲 Load Sample Dataset", type="primary", use_container_width=True):
                try:
                    df = load_sample_dataset()
                    st.session_state.df = df
                    st.session_state.original_df = df.copy()
                    st.success(f"✅ Loaded {len(df)} rows! Go to the Upload tab →")
                    st.balloons()
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        
        else:  # Learn first
            st.success("✅ Smart choice!")
            st.markdown("""
            **Recommended learning path:**
            
            1. 📖 Read the **Interactive Tutorial** above
            2. 🎲 Load the **Sample Dataset**
            3. 📊 Explore the **Upload** tab
            4. 🔍 Try **EDA** (Exploratory Data Analysis)
            5. 📈 Create your first **Chart**
            6. 🤖 Train your first **ML Model**
            """)
            st.info("💡 Take your time - there's no rush!")
    
    with wizard_col2:
        st.markdown("**Need Help?**")
        st.info("""
        📖 Tutorial above
        
        💡 Pro Tips below
        
        🎲 Sample datasets
        
        ❓ Hover over (?) icons for help
        """)
    
    st.markdown("---")
    
    # Enhanced sample dataset gallery
    with st.expander("🎲 Sample Dataset Gallery - Try These!", expanded=False):
        st.markdown("### 🌟 Featured Datasets")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **🌸 Iris Flowers**
            
            Classic ML dataset
            - **Rows:** 150 | **Columns:** 5
            - **Level:** Beginner
            - **Use for:** Classification, Clustering
            """)
            if st.button("🚀 Load Iris", use_container_width=True, key="home_iris"):
                from src.sample_datasets import SampleDatasetGallery
                gallery = SampleDatasetGallery()
                df = gallery.generate_sample_data('iris')
                st.session_state.df = df
                st.session_state.original_df = df.copy()
                st.session_state.file_metadata = {'filename': 'iris.csv', 'format': 'sample'}
                st.success("✅ Loaded Iris dataset!")
                st.info("👉 Go to the Upload tab to explore!")
        
        with col2:
            st.markdown("""
            **🏠 Housing Prices**
            
            Real estate analysis
            - **Rows:** 506 | **Columns:** 14
            - **Level:** Intermediate
            - **Use for:** Regression, Price Prediction
            """)
            if st.button("🚀 Load Housing", use_container_width=True, key="home_housing"):
                from src.sample_datasets import SampleDatasetGallery
                gallery = SampleDatasetGallery()
                df = gallery.generate_sample_data('housing')
                st.session_state.df = df
                st.session_state.original_df = df.copy()
                st.session_state.file_metadata = {'filename': 'housing.csv', 'format': 'sample'}
                st.success("✅ Loaded Housing dataset!")
                st.info("👉 Go to the Upload tab to explore!")
        
        with col3:
            st.markdown("""
            **🚢 Titanic Survival**
            
            Historical disaster data
            - **Rows:** 891 | **Columns:** 12
            - **Level:** Intermediate
            - **Use for:** Classification, Data Cleaning
            """)
            if st.button("🚀 Load Titanic", use_container_width=True, key="home_titanic"):
                from src.sample_datasets import SampleDatasetGallery
                gallery = SampleDatasetGallery()
                df = gallery.generate_sample_data('titanic')
                st.session_state.df = df
                st.session_state.original_df = df.copy()
                st.session_state.file_metadata = {'filename': 'titanic.csv', 'format': 'sample'}
                st.success("✅ Loaded Titanic dataset!")
                st.info("👉 Go to the Upload tab to explore!")
        
        st.markdown("---")
        
        # More datasets preview
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**📈 More Available:**")
            st.caption("• Sales Forecasting (Time Series)")
            st.caption("• Customer Churn (Business Analytics)")
            st.caption("• E-commerce Transactions (Mixed Analysis)")
        
        with col2:
            st.info("🎯 **Want to see all datasets?**\n\nGo to **Upload Tab** → **Browse Sample Dataset Gallery** for the complete collection with detailed descriptions, tags, and learning objectives!")
        
        st.success("💡 **Pro Tip:** Each dataset comes with built-in data quality issues to practice your data cleaning skills!")
    
    # Tips section
    with st.expander("💡 Pro Tips"):
        st.markdown("""
        - **Data Cleaning:** Use the sidebar tools to handle missing values
        - **Visualizations:** Start with histograms to understand distributions
        - **ML Models:** Ensure you have at least 2 numeric columns
        - **Export:** Download your processed data anytime from the Reports tab
        - **Performance:** For large datasets (>10K rows), consider sampling first
        """)


def render_upload_tab():
    """Enhanced upload tab with drag-and-drop, gallery, and quick fixes."""
    st.header("📊 Data Upload & Management")
    
    if st.session_state.df is not None:
        # Enhanced data info display
        info = get_dataset_info(st.session_state.df)
        
        # Data overview metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Total Rows", f"{info['rows']:,}")
        with col2:
            st.metric("📋 Columns", info["columns"])
        with col3:
            missing_pct = (info["total_missing"] / (info['rows'] * info['columns'])) * 100 if info['rows'] > 0 else 0
            st.metric("❓ Missing Values", info["total_missing"], 
                     delta=f"{missing_pct:.1f}%" if info["total_missing"] > 0 else "Clean")
        with col4:
            st.metric("💾 Memory Usage", info["memory_usage"])
        
        # Quick actions bar
        st.markdown("---")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if st.button("🔧 Quick Fixes", use_container_width=True, help="Smart data quality fixes"):
                st.session_state.show_quick_fixes = True
        with col2:
            if st.button("📊 Data Quality", use_container_width=True, help="Comprehensive quality assessment"):
                st.session_state.show_data_quality = True
        with col3:
            if st.button("💾 Export Data", use_container_width=True, help="Export processed data"):
                st.session_state.show_export = True
        with col4:
            if st.button("↩️ Reset Original", use_container_width=True, help="Reset to original data"):
                st.session_state.df = st.session_state.original_df.copy()
                st.success("✅ Reset to original data!")
                st.rerun()
        
        # Conditional sections based on button clicks
        if st.session_state.get('show_quick_fixes', False):
            st.markdown("---")
            from src.smart_quick_fixes import create_smart_quick_fixes_ui
            updated_df = create_smart_quick_fixes_ui(st.session_state.df)
            if updated_df is not None:
                st.session_state.df = updated_df
            
            if st.button("❌ Close Quick Fixes"):
                st.session_state.show_quick_fixes = False
                st.rerun()
        
        if st.session_state.get('show_data_quality', False):
            st.markdown("---")
            from src.data_quality import DataQualityAssessor, create_missing_values_heatmap, create_quality_gauge_chart
            
            st.markdown("### 🔍 Data Quality Assessment")
            assessor = DataQualityAssessor(st.session_state.df)
            
            with st.spinner("Analyzing data quality..."):
                report = assessor.generate_full_report()
            
            # Quality score
            overall_score = report['overall_score']['overall']
            col1, col2 = st.columns(2)
            with col1:
                fig = create_quality_gauge_chart(overall_score, "Overall Quality")
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                if overall_score >= 90:
                    st.success(f"🎉 **Excellent Quality** ({overall_score:.0f}%)")
                elif overall_score >= 75:
                    st.info(f"✅ **Good Quality** ({overall_score:.0f}%)")
                else:
                    st.warning(f"⚠️ **Needs Improvement** ({overall_score:.0f}%)")
                
                st.markdown("**Key Issues:**")
                if 'missing_percentage' in report['missing_patterns'] and report['missing_patterns']['missing_percentage'] > 0:
                    st.caption(f"• Missing values: {report['missing_patterns']['missing_percentage']:.1f}%")
                if report['duplicates']['count'] > 0:
                    st.caption(f"• Duplicates: {report['duplicates']['count']}")
                else:
                    st.caption("• No major issues detected")
            
            if st.button("❌ Close Quality Assessment"):
                st.session_state.show_data_quality = False
                st.rerun()
        
        if st.session_state.get('show_export', False):
            st.markdown("---")
            from src.file_loaders import create_export_ui
            create_export_ui(st.session_state.df)
            
            if st.button("❌ Close Export"):
                st.session_state.show_export = False
                st.rerun()
        
        st.markdown("---")
        
        # Enhanced data preview
        st.subheader("📋 Data Preview")
        
        col1, col2 = st.columns([2, 1])
        with col1:
            n_rows = st.slider("Rows to display", 5, min(100, len(st.session_state.df)), 20)
        with col2:
            show_info = st.checkbox("Show column info", value=False)
        
        # Main data display
        if show_info:
            # Show data with column info
            col_info = []
            for col in st.session_state.df.columns:
                dtype = str(st.session_state.df[col].dtype)
                missing = st.session_state.df[col].isnull().sum()
                unique = st.session_state.df[col].nunique()
                col_info.append(f"{col}\n({dtype}, {missing} missing, {unique} unique)")
            
            # Create a copy with enhanced column names
            display_df = st.session_state.df.head(n_rows).copy()
            display_df.columns = col_info
            st.dataframe(display_df, use_container_width=True)
        else:
            st.dataframe(st.session_state.df.head(n_rows), use_container_width=True)
        
        # Expandable sections
        with st.expander("📊 Column Details & Statistics"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**📋 Column Information:**")
                col_info_df = pd.DataFrame(info['column_info'])
                st.dataframe(col_info_df, use_container_width=True)
            
            with col2:
                numeric_cols = st.session_state.df.select_dtypes(include=['number']).columns
                if len(numeric_cols) > 0:
                    st.markdown("**📈 Numeric Statistics:**")
                    st.dataframe(st.session_state.df[numeric_cols].describe(), use_container_width=True)
                else:
                    st.info("No numeric columns for statistics")
        
        # Sample of each column type
        with st.expander("🔍 Sample Values by Column"):
            col_types = st.session_state.df.dtypes.groupby(str).groups
            
            for dtype, cols in col_types.items():
                st.markdown(f"**{dtype} columns ({len(cols)}):**")
                for col in cols[:5]:  # Show first 5 columns of each type
                    sample_values = st.session_state.df[col].dropna().head(5).tolist()
                    st.caption(f"• **{col}**: {', '.join(map(str, sample_values))}")
                if len(cols) > 5:
                    st.caption(f"... and {len(cols) - 5} more columns")
    
    else:
        # No data loaded - show upload options
        st.info("📁 **No data loaded yet.** Choose an option below to get started!")
        
        # Upload options
        upload_option = st.radio(
            "How would you like to load data?",
            ["📁 Upload Your Own File", "🎲 Browse Sample Dataset Gallery", "⚡ Quick Sample Load"],
            horizontal=False
        )
        
        if upload_option == "📁 Upload Your Own File":
            from src.file_loaders import create_file_upload_ui
            create_file_upload_ui()
        
        elif upload_option == "🎲 Browse Sample Dataset Gallery":
            from src.sample_datasets import create_sample_dataset_gallery
            create_sample_dataset_gallery()
        
        else:  # Quick Sample Load
            st.markdown("### ⚡ Quick Sample Datasets")
            st.markdown("Load popular datasets instantly for learning and experimentation:")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("🌸 **Iris Flowers**\n\nClassic ML dataset\n150 rows, 5 columns", use_container_width=True):
                    from src.sample_datasets import SampleDatasetGallery
                    gallery = SampleDatasetGallery()
                    df = gallery.generate_sample_data('iris')
                    st.session_state.df = df
                    st.session_state.original_df = df.copy()
                    st.session_state.file_metadata = {'filename': 'iris.csv', 'format': 'sample'}
                    st.success("✅ Loaded Iris dataset!")
                    st.rerun()
            
            with col2:
                if st.button("🏠 **Housing Prices**\n\nRegression analysis\n506 rows, 14 columns", use_container_width=True):
                    from src.sample_datasets import SampleDatasetGallery
                    gallery = SampleDatasetGallery()
                    df = gallery.generate_sample_data('housing')
                    st.session_state.df = df
                    st.session_state.original_df = df.copy()
                    st.session_state.file_metadata = {'filename': 'housing.csv', 'format': 'sample'}
                    st.success("✅ Loaded Housing dataset!")
                    st.rerun()
            
            with col3:
                if st.button("🚢 **Titanic Survival**\n\nClassification + missing data\n891 rows, 12 columns", use_container_width=True):
                    from src.sample_datasets import SampleDatasetGallery
                    gallery = SampleDatasetGallery()
                    df = gallery.generate_sample_data('titanic')
                    st.session_state.df = df
                    st.session_state.original_df = df.copy()
                    st.session_state.file_metadata = {'filename': 'titanic.csv', 'format': 'sample'}
                    st.success("✅ Loaded Titanic dataset!")
                    st.rerun()
            
            st.info("💡 **Want more options?** Use the 'Browse Sample Dataset Gallery' above for 6+ datasets with detailed descriptions!")


def render_eda_tab():
    """Enhanced EDA tab with multi-chart dashboard."""
    st.header("🔍 Exploratory Data Analysis")
    
    if st.session_state.df is None:
        st.info("📊 Upload data first")
        return
    
    # EDA mode selector
    eda_mode = st.radio(
        "Choose EDA Mode:",
        ["🎯 Smart Recommendations", "📊 Summary Cards", "⚡ Quick Dashboard", "🎨 Custom Dashboard", "🔗 Linked Brushing", "🔍 Data Quality", "💡 Insights"],
        horizontal=False,
        help="Smart: AI recommendations | Summary: Key metrics | Quick: Auto-generated | Custom: Build your own | Linked: Interactive filtering | Quality: Data quality assessment | Insights: Text analysis"
    )
    
    st.markdown("---")
    
    if eda_mode == "🎯 Smart Recommendations":
        create_recommended_dashboard(st.session_state.df)
    
    elif eda_mode == "📊 Summary Cards":
        create_summary_cards_dashboard(st.session_state.df)
    
    elif eda_mode == "⚡ Quick Dashboard":
        create_quick_eda_dashboard(st.session_state.df)
    
    elif eda_mode == "🎨 Custom Dashboard":
        create_eda_dashboard_ui(st.session_state.df)
    
    elif eda_mode == "🔗 Linked Brushing":
        create_linked_brushing_dashboard(st.session_state.df)
    
    elif eda_mode == "🔍 Data Quality":
        from src.data_quality import (
            DataQualityAssessor, 
            create_missing_values_heatmap,
            create_quality_gauge_chart,
            create_outlier_boxplot
        )
        
        st.markdown("### 🔍 Comprehensive Data Quality Assessment")
        
        # Create assessor
        assessor = DataQualityAssessor(st.session_state.df)
        
        # Generate full report
        with st.spinner("🔍 Analyzing data quality..."):
            report = assessor.generate_full_report()
        
        # Overall Quality Score
        st.markdown("#### 📊 Overall Data Quality Score")
        col1, col2, col3, col4 = st.columns(4)
        
        overall_score = report['overall_score']
        with col1:
            fig = create_quality_gauge_chart(overall_score['overall'], "Overall Quality")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = create_quality_gauge_chart(overall_score['scores']['completeness'], "Completeness")
            st.plotly_chart(fig, use_container_width=True)
        with col3:
            fig = create_quality_gauge_chart(overall_score['scores']['uniqueness'], "Uniqueness")
            st.plotly_chart(fig, use_container_width=True)
        with col4:
            fig = create_quality_gauge_chart(overall_score['scores']['validity'], "Validity")
            st.plotly_chart(fig, use_container_width=True)
        
        # Quality Level
        if overall_score['overall'] >= 90:
            st.success(f"🎉 **{overall_score['level']}** - Your data quality is excellent!")
        elif overall_score['overall'] >= 75:
            st.info(f"✅ **{overall_score['level']}** - Your data quality is good!")
        elif overall_score['overall'] >= 60:
            st.warning(f"⚠️ **{overall_score['level']}** - Your data quality needs improvement")
        else:
            st.error(f"❌ **{overall_score['level']}** - Your data quality needs significant improvement")
        
        st.markdown("---")
        
        # Missing Values Analysis
        st.markdown("#### 🔍 Missing Values Analysis")
        missing_info = report['missing_patterns']
        
        col1, col2 = st.columns([2, 1])
        with col1:
            fig = create_missing_values_heatmap(st.session_state.df)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("**Pattern Detected:**")
            st.info(missing_info['pattern'])
            if 'missing_percentage' in missing_info:
                st.metric("Missing Data", f"{missing_info['missing_percentage']:.2f}%")
                st.metric("Affected Columns", missing_info['affected_columns'])
            st.markdown("**Recommendation:**")
            st.success(missing_info['recommendation'])
        
        st.markdown("---")
        
        # Duplicate Detection
        st.markdown("#### 🔄 Duplicate Detection")
        dup_info = report['duplicates']
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Duplicate Rows", dup_info['count'])
        with col2:
            st.metric("Percentage", f"{dup_info['percentage']:.2f}%")
        with col3:
            if dup_info['count'] > 0:
                st.error("⚠️ Duplicates Found")
            else:
                st.success("✅ No Duplicates")
        
        if dup_info['count'] > 0:
            st.warning(f"💡 {dup_info['recommendation']}")
            
            # Quick fix button
            if st.button("🔧 Remove Duplicates", type="primary"):
                original_len = len(st.session_state.df)
                st.session_state.df = st.session_state.df.drop_duplicates()
                new_len = len(st.session_state.df)
                st.success(f"✅ Removed {original_len - new_len} duplicate rows!")
                st.rerun()
        
        st.markdown("---")
        
        # Outlier Detection
        st.markdown("#### 📊 Outlier Detection")
        
        outlier_method = st.selectbox(
            "Select Detection Method:",
            ["IQR (Interquartile Range)", "Z-Score", "Isolation Forest", "Local Outlier Factor"],
            help="Different methods for detecting outliers"
        )
        
        method_map = {
            "IQR (Interquartile Range)": "iqr",
            "Z-Score": "zscore",
            "Isolation Forest": "isolation_forest",
            "Local Outlier Factor": "lof"
        }
        
        outlier_info = assessor.detect_outliers(method_map[outlier_method])
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Outliers", outlier_info['total_outliers'])
        with col2:
            st.metric("Affected Columns", outlier_info['affected_columns'])
        
        if outlier_info['total_outliers'] > 0:
            st.warning(f"⚠️ Found {outlier_info['total_outliers']} outliers using {outlier_method}")
            
            # Show outliers by column
            with st.expander("📋 View Outliers by Column"):
                for col, info in outlier_info['outliers'].items():
                    st.markdown(f"**{col}**: {info['count']} outliers ({info['percentage']:.2f}%)")
                    
                    # Show boxplot
                    fig = create_outlier_boxplot(st.session_state.df, col)
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("✅ No outliers detected!")
        
        st.markdown("---")
        
        # Data Type Consistency
        st.markdown("#### 🔤 Data Type Consistency")
        type_info = report['type_consistency']
        
        if type_info['count'] == 0:
            st.success("✅ All data types are consistent!")
        else:
            st.warning(f"⚠️ Found {type_info['count']} type inconsistencies")
            
            for issue in type_info['issues']:
                with st.expander(f"❌ {issue['column']} - {issue['issue']}"):
                    st.write(f"**Issue**: {issue['issue']}")
                    if 'types' in issue:
                        st.write(f"**Types found**: {', '.join(issue['types'])}")
                    st.info(f"💡 **Recommendation**: {issue['recommendation']}")
        
        st.markdown("---")
        
        # Quick Fix Actions
        st.markdown("#### 🔧 Quick Fix Actions")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🧹 Fill Missing Values", use_container_width=True):
                strategy = st.selectbox("Strategy:", ["mean", "median", "mode", "forward fill", "backward fill"])
                if st.button("Apply", key="fill_missing"):
                    numeric_cols = st.session_state.df.select_dtypes(include=[np.number]).columns
                    if strategy in ["mean", "median"]:
                        st.session_state.df[numeric_cols] = st.session_state.df[numeric_cols].fillna(
                            st.session_state.df[numeric_cols].agg(strategy)
                        )
                    elif strategy == "mode":
                        for col in st.session_state.df.columns:
                            st.session_state.df[col].fillna(st.session_state.df[col].mode()[0], inplace=True)
                    elif strategy == "forward fill":
                        st.session_state.df.fillna(method='ffill', inplace=True)
                    else:  # backward fill
                        st.session_state.df.fillna(method='bfill', inplace=True)
                    st.success("✅ Missing values filled!")
                    st.rerun()
        
        with col2:
            if st.button("🗑️ Remove Outliers", use_container_width=True):
                st.info("This will remove rows with outliers detected by IQR method")
                if st.button("Confirm Remove", key="remove_outliers"):
                    numeric_cols = st.session_state.df.select_dtypes(include=[np.number]).columns
                    original_len = len(st.session_state.df)
                    
                    for col in numeric_cols:
                        Q1 = st.session_state.df[col].quantile(0.25)
                        Q3 = st.session_state.df[col].quantile(0.75)
                        IQR = Q3 - Q1
                        lower = Q1 - 1.5 * IQR
                        upper = Q3 + 1.5 * IQR
                        st.session_state.df = st.session_state.df[
                            (st.session_state.df[col] >= lower) & (st.session_state.df[col] <= upper)
                        ]
                    
                    new_len = len(st.session_state.df)
                    st.success(f"✅ Removed {original_len - new_len} rows with outliers!")
                    st.rerun()
        
        with col3:
            if st.button("↩️ Reset to Original", use_container_width=True):
                if st.button("Confirm Reset", key="reset_data"):
                    st.session_state.df = st.session_state.original_df.copy()
                    st.success("✅ Data reset to original!")
                    st.rerun()
    
    else:  # Insights mode - NOW WITH AI!
        st.markdown("### 🤖 AI-Powered Insights")
        
        if AI_FEATURES_AVAILABLE:
            col1, col2 = st.columns(2)
            with col1:
                if st.button("💡 Generate AI Insights", type="primary", use_container_width=True):
                    with st.spinner("🤖 AI analyzing your data..."):
                        ai_engine = AIInsightsEngine()
                        insights = ai_engine.generate_insights(st.session_state.df)
                        
                        for i, insight in enumerate(insights, 1):
                            st.info(f"**Insight {i}:** {insight}")
            
            with col2:
                if st.button("📊 Smart Data Profile", type="secondary", use_container_width=True):
                    with st.spinner("📊 Profiling your data..."):
                        profiler = SmartDataProfiler()
                        profile = profiler.generate_profile_report(st.session_state.df)
                        
                        # Quality Score
                        st.markdown("### 📈 Data Quality Score")
                        quality = profile['quality_score']
                        col_a, col_b, col_c = st.columns(3)
                        with col_a:
                            st.metric("Overall", f"{quality['overall']:.1f}%", quality['level'])
                        with col_b:
                            st.metric("Completeness", f"{quality['completeness']:.1f}%")
                        with col_c:
                            st.metric("Uniqueness", f"{quality['uniqueness']:.1f}%")
                        
                        # Missing Data Analysis
                        if 'missing_analysis' in profile and 'total_missing' in profile['missing_analysis'] and profile['missing_analysis']['total_missing'] > 0:
                            st.markdown("### ⚠️ Missing Data Analysis")
                            st.warning(f"**Pattern:** {profile['missing_analysis']['pattern']}")
                            st.info(f"**Recommendation:** {profile['missing_analysis']['recommendation']}")
        
        else:
            # Fallback to basic insights
            if st.button("💡 Generate Insights", type="primary"):
                with st.spinner("Analyzing..."):
                    insights = generate_insights(st.session_state.df)
                    
                    if insights['top_correlations']:
                        st.markdown("**🔗 Top Correlations:**")
                        for corr in insights['top_correlations']:
                            st.markdown(f"• {corr}")
                    
                    if insights['frequent_categories']:
                        st.markdown("**📊 Frequent Categories:**")
                        for cat in insights['frequent_categories']:
                            st.markdown(f"• {cat}")


def render_visualize_tab():
    """Enhanced visualize tab with more interactivity."""
    st.header("📈 Interactive Visualizations")
    
    if st.session_state.df is None:
        st.info("📈 Upload data first to create visualizations")
        st.markdown("**Tip:** Load the sample dataset from the sidebar to try it out!")
        return
    
    df = st.session_state.df
    
    # Visualization mode selector
    viz_mode = st.radio(
        "Choose Visualization Type:",
        ["📊 Basic Charts", "📈 Advanced Statistical Charts", "⏰ Time Series Analysis", "🎲 3D Visualizations", "🎬 Animated Charts", "🌳 Hierarchical Charts", "🌊 Flow Diagrams"],
        horizontal=False,
        help="Basic: Standard | Advanced: Statistical | Time Series: Temporal | 3D: Three-dimensional | Animated: Dynamic | Hierarchical: Nested | Flow: Connections | Builder: Custom charts"
    )
    
    st.markdown("---")
    
    if viz_mode == "📈 Advanced Statistical Charts":
        from src.viz_advanced import create_statistical_charts_ui
        create_statistical_charts_ui(df)
        return
    
    elif viz_mode == "⏰ Time Series Analysis":
        from src.viz_timeseries import create_timeseries_charts_ui
        create_timeseries_charts_ui(df)
        return
    
    elif viz_mode == "🎲 3D Visualizations":
        from src.viz_3d import create_3d_charts_ui
        create_3d_charts_ui(df)
        return
    
    elif viz_mode == "🎬 Animated Charts":
        from src.viz_animated import create_animated_charts_ui
        create_animated_charts_ui(df)
        return
    
    elif viz_mode == "🌳 Hierarchical Charts":
        from src.viz_hierarchical import create_hierarchical_charts_ui
        create_hierarchical_charts_ui(df)
        return
    
    elif viz_mode == "🌊 Flow Diagrams":
        from src.viz_flow import create_flow_diagrams_ui
        create_flow_diagrams_ui(df)
        return
    
    
    # Basic charts mode
    col_types = detect_column_types(df)
    numeric_cols = col_types['numeric']
    categorical_cols = col_types['categorical']
    
    # Chart selection with descriptions
    st.markdown("### Choose Your Visualization")
    col1, col2 = st.columns([1, 2])
    
    with col1:
        chart_type = st.selectbox(
            "Chart Type",
            ['Histogram', 'Boxplot', 'Scatter', 'Line', 'Bar', 'Correlation Heatmap'],
            help="Select the type of chart you want to create"
        )
    
    with col2:
        # Chart descriptions
        descriptions = {
            'Histogram': "📊 Shows the distribution of a numeric variable",
            'Boxplot': "📦 Displays quartiles and outliers",
            'Scatter': "🔵 Shows relationship between two variables",
            'Line': "📈 Displays trends over time or sequence",
            'Bar': "📊 Compares values across categories",
            'Correlation Heatmap': "🔥 Shows correlations between all numeric variables"
        }
        st.info(descriptions.get(chart_type, ""))
    
    st.markdown("---")
    
    # Dynamic chart configuration
    if chart_type == 'Histogram' and numeric_cols:
        col1, col2 = st.columns(2)
        with col1:
            col = st.selectbox("Select Column", numeric_cols)
        with col2:
            bins = st.slider("Number of Bins", 10, 100, 30, help="More bins = more detail")
        
        if st.button("🎨 Generate Chart", type="primary", use_container_width=True):
            with st.spinner("Creating visualization..."):
                fig = create_histogram(df, col, bins)
                st.plotly_chart(fig, use_container_width=True)
                st.success("✅ Chart created! You can interact with it (zoom, pan, hover)")
    
    elif chart_type == 'Boxplot' and numeric_cols:
        col1, col2 = st.columns(2)
        with col1:
            col = st.selectbox("Select Column", numeric_cols)
        with col2:
            group_by = st.selectbox("Group By (optional)", ['None'] + categorical_cols)
        
        if st.button("🎨 Generate Chart", type="primary", use_container_width=True):
            with st.spinner("Creating visualization..."):
                group = None if group_by == 'None' else group_by
                fig = create_boxplot(df, col, group)
                st.plotly_chart(fig, use_container_width=True)
                st.success("✅ Chart created!")
    
    elif chart_type == 'Scatter' and len(numeric_cols) >= 2:
        col1, col2, col3 = st.columns(3)
        with col1:
            x_col = st.selectbox("X-axis", numeric_cols)
        with col2:
            y_col = st.selectbox("Y-axis", [c for c in numeric_cols if c != x_col])
        with col3:
            color_col = st.selectbox("Color By (optional)", ['None'] + categorical_cols)
        
        if st.button("🎨 Generate Chart", type="primary", use_container_width=True):
            with st.spinner("Creating visualization..."):
                color = None if color_col == 'None' else color_col
                fig = create_scatter(df, x_col, y_col, color)
                st.plotly_chart(fig, use_container_width=True)
                st.success("✅ Chart created!")
    
    elif chart_type == 'Correlation Heatmap' and len(numeric_cols) >= 2:
        st.info(f"📊 This will show correlations between {len(numeric_cols)} numeric columns")
        
        if st.button("🎨 Generate Heatmap", type="primary", use_container_width=True):
            with st.spinner("Calculating correlations..."):
                fig = create_correlation_heatmap(df)
                st.plotly_chart(fig, use_container_width=True)
                st.success("✅ Heatmap created! Darker colors = stronger correlations")
    
    else:
        st.warning(f"⚠️ Not enough data for {chart_type}. Try a different chart type or load more data.")


def render_ml_tab():
    """Enhanced ML Lab with 50+ algorithms across all task types."""
    from src.ml_models_registry import get_models_by_task, get_model_info, recommend_models_for_data
    from src.ml_trainer import MLTrainer
    from src.ml_automl import AutoML
    
    st.header("🤖 Machine Learning Laboratory")
    
    if st.session_state.df is None:
        st.info("🤖 Upload data first to train ML models")
        return
    
    df = st.session_state.df
    col_types = detect_column_types(df)
    numeric_cols = col_types['numeric']
    categorical_cols = col_types['categorical']
    
    # AI Recommendation System
    st.markdown("### 🤖 AI-Powered Model Recommendations")
    
    with st.expander("🔍 Click to Get AI Recommendations for Your Data", expanded=False):
        if st.button("🤖 Analyze Data & Recommend Models", type="primary", use_container_width=True):
            with st.spinner("🤖 AI analyzing your data..."):
                # Determine if we have a target
                target_col = None
                if len(numeric_cols) >= 2:
                    target_col = numeric_cols[0]  # Use first numeric as example
                
                recommendations = recommend_models_for_data(df, target_column=target_col)
                
                # Display recommendations
                st.markdown("#### 📊 Data Characteristics")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Samples", recommendations['data_characteristics']['n_samples'])
                with col2:
                    st.metric("Numeric Features", recommendations['data_characteristics']['n_numeric_features'])
                with col3:
                    st.metric("Categorical", recommendations['data_characteristics']['n_categorical_features'])
                with col4:
                    st.metric("Missing %", f"{recommendations['data_characteristics']['missing_percentage']:.1f}%")
                
                # Suggested task
                if recommendations['suggested_task']:
                    st.markdown("#### 🎯 Recommended Task Type")
                    confidence = recommendations['task_confidence'] * 100
                    st.success(f"**{recommendations['suggested_task'].replace('_', ' ').title()}** (Confidence: {confidence:.0f}%)")
                
                # Top 5 recommended models
                st.markdown("#### 🏆 Top 5 Recommended Models")
                for i, model in enumerate(recommendations['recommended_models'], 1):
                    with st.container():
                        col_a, col_b = st.columns([3, 1])
                        with col_a:
                            st.markdown(f"**{i}. {model['model_name']}** (Score: {model['score']}/100)")
                            for reason in model['reasons']:
                                st.caption(reason)
                        with col_b:
                            st.metric("Complexity", model['complexity'])
                            st.caption(f"⏱️ {model['training_time']}")
                
                # Warnings
                if recommendations['warnings']:
                    st.markdown("#### ⚠️ Warnings")
                    for warning in recommendations['warnings']:
                        st.warning(warning)
                
                # Tips
                if recommendations['tips']:
                    st.markdown("#### 💡 Tips")
                    for tip in recommendations['tips']:
                        st.info(tip)
    
    st.markdown("---")
    
    # Task type selection
    st.markdown("### 🎯 Select ML Task")
    
    task_descriptions = {
        'regression': '📈 Predict continuous values (e.g., price, temperature, sales)',
        'classification': '🎯 Predict categories (e.g., spam/not spam, disease type)',
        'clustering': '🔍 Group similar data points (unsupervised learning)',
        'dimensionality_reduction': '📊 Reduce features for visualization (2D/3D plots)'
    }
    
    # Helper function to detect task type
    def detect_task_type(df, target_col):
        """Automatically detect if target is for regression or classification."""
        if target_col not in df.columns:
            return None
        
        target_data = df[target_col].dropna()
        
        # Check if numeric
        if pd.api.types.is_numeric_dtype(target_data):
            # Check number of unique values
            n_unique = target_data.nunique()
            n_samples = len(target_data)
            
            # If less than 20 unique values or less than 5% unique, likely classification
            if n_unique < 20 or (n_unique / n_samples) < 0.05:
                return 'classification'
            else:
                return 'regression'
        else:
            # Categorical data = classification
            return 'classification'
    
    task_type = st.radio(
        "Choose Task Type:",
        ['regression', 'classification', 'clustering', 'dimensionality_reduction'],
        format_func=lambda x: x.replace('_', ' ').title(),
        horizontal=True,
        help="Select the type of machine learning task"
    )
    
    st.info(task_descriptions[task_type])
    st.markdown("---")
    
    # Get available models for selected task
    available_models = get_models_by_task(task_type)
    model_names = {key: info['name'] for key, info in available_models.items()}
    
    if not available_models:
        st.warning(f"⚠️ No models available for {task_type}")
        return
    
    # Show model count
    st.markdown(f"### 🤖 Available Models: **{len(available_models)}**")
    
    # Training mode selection
    col1, col2 = st.columns(2)
    with col1:
        mode = st.radio(
            "Training Mode",
            ["Single Model", "AutoML (Compare All)"],
            help="Train one model or compare all models automatically"
        )
    
    with col2:
        if mode == "Single Model":
            selected_model = st.selectbox(
                "Select Model",
                list(model_names.keys()),
                format_func=lambda x: model_names[x]
            )
            model_info = available_models[selected_model]
            st.caption(f"📊 {model_info['description']}")
            
            # Show model details
            with st.expander("ℹ️ Model Details"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Pros:**")
                    for pro in model_info['pros']:
                        st.markdown(f"✅ {pro}")
                with col_b:
                    st.markdown("**Cons:**")
                    for con in model_info['cons']:
                        st.markdown(f"⚠️ {con}")
    
    st.markdown("---")
    
    # Feature selection based on task type
    if task_type in ['regression', 'classification']:
        # Supervised learning - need target and features
        if len(numeric_cols) < 2:
            st.warning("⚠️ Need at least 2 numeric columns (1 target + 1 feature)")
            return
        
        col1, col2 = st.columns(2)
        with col1:
            if task_type == 'classification':
                # For classification, allow categorical targets
                all_cols = numeric_cols + categorical_cols
                target = st.selectbox(
                    "🎯 Target Variable", 
                    all_cols,
                    help="The variable you want to predict (can be categorical)"
                )
            else:
                target = st.selectbox(
                    "🎯 Target Variable", 
                    numeric_cols,
                    help="The variable you want to predict"
                )
        
        # Validate task type matches target variable
        detected_task = detect_task_type(df, target)
        if detected_task and detected_task != task_type:
            st.error(f"""
            ⚠️ **Task Type Mismatch!**
            
            You selected **{task_type}** but your target variable '{target}' appears to be for **{detected_task}**.
            
            **Reason:** 
            - **Regression** is for continuous values (many unique numbers like prices, temperatures)
            - **Classification** is for categories (few unique values like Yes/No, types, classes)
            
            **Your target '{target}'** has {df[target].nunique()} unique values out of {len(df[target].dropna())} samples.
            
            **Please either:**
            1. Change task type to **{detected_task.upper()}**, OR
            2. Select a different target variable
            """)
            return
        
        with col2:
            features = [c for c in numeric_cols if c != target]
            selected = st.multiselect(
                "📊 Feature Variables", 
                features, 
                default=features[:min(3, len(features))],
                help="Variables used to make predictions"
            )
        
        if not selected:
            st.warning("⚠️ Please select at least one feature variable")
            return
            
    elif task_type == 'clustering':
        # Unsupervised learning - only features
        if len(numeric_cols) < 2:
            st.warning("⚠️ Need at least 2 numeric columns for clustering")
            return
        
        selected = st.multiselect(
            "📊 Select Features for Clustering", 
            numeric_cols, 
            default=numeric_cols[:min(3, len(numeric_cols))],
            help="Variables used to find clusters"
        )
        target = None
        
        if not selected:
            st.warning("⚠️ Please select at least two features")
            return
            
    else:  # dimensionality_reduction
        if len(numeric_cols) < 3:
            st.warning("⚠️ Need at least 3 numeric columns for dimensionality reduction")
            return
        
        selected = st.multiselect(
            "📊 Select Features to Reduce", 
            numeric_cols, 
            default=numeric_cols,
            help="All features will be reduced to 2D/3D"
        )
        target = None
        
        if len(selected) < 3:
            st.warning("⚠️ Please select at least 3 features")
            return
    
    # Show data split info
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📊 Total Samples", len(df))
    with col2:
        if task_type in ['regression', 'classification']:
            st.metric("🎯 Training (80%)", int(len(df) * 0.8))
        else:
            st.metric("🎯 All Data Used", len(df))
    with col3:
        if task_type in ['regression', 'classification']:
            st.metric("✅ Testing (20%)", int(len(df) * 0.2))
        else:
            st.metric("📊 Unsupervised", "No split")
    
    st.markdown("---")
    
    # Train button
    button_text = "🚀 Train Model" if mode == "Single Model" else f"🚀 Train All {len(available_models)} Models (AutoML)"
    
    if st.button(button_text, type="primary", use_container_width=True):
        
        if mode == "Single Model":
            model_display_name = model_names[selected_model]
            with st.spinner(f"🔄 Training {model_display_name}..."):
                try:
                    trainer = MLTrainer()
                    
                    if task_type in ['regression', 'classification']:
                        X_train, X_test, y_train, y_test, scaler = trainer.prepare_data(
                            df, target, selected
                        )
                        
                        if task_type == 'regression':
                            results = trainer.train_regression_model(
                                selected_model, X_train, y_train, X_test, y_test
                            )
                            
                            st.success(f"✅ {model_display_name} trained successfully!")
                            
                            # Performance metrics
                            st.markdown("### 📈 Model Performance")
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("R² Score", f"{results['test_metrics']['r2']:.4f}")
                            with col2:
                                st.metric("RMSE", f"{results['test_metrics']['rmse']:.4f}")
                            with col3:
                                st.metric("MAE", f"{results['test_metrics']['mae']:.4f}")
                        
                        else:  # classification
                            results = trainer.train_classification_model(
                                selected_model, X_train, y_train, X_test, y_test
                            )
                            
                            st.success(f"✅ {model_display_name} trained successfully!")
                            
                            # Performance metrics
                            st.markdown("### 📈 Model Performance")
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Accuracy", f"{results['test_metrics']['accuracy']:.4f}")
                            with col2:
                                st.metric("Precision", f"{results['test_metrics']['precision']:.4f}")
                            with col3:
                                st.metric("Recall", f"{results['test_metrics']['recall']:.4f}")
                            with col4:
                                st.metric("F1-Score", f"{results['test_metrics']['f1']:.4f}")
                        
                        # Feature importance
                        if results.get('feature_importance'):
                            st.markdown("### 🎯 Feature Importance")
                            importance_df = pd.DataFrame(
                                list(results['feature_importance'].items()),
                                columns=['Feature', 'Importance']
                            ).sort_values('Importance', ascending=False)
                            st.dataframe(importance_df, use_container_width=True)
                    
                    elif task_type == 'clustering':
                        # Clustering - unsupervised learning
                        X = df[selected].dropna()
                        
                        results = trainer.train_clustering_model(
                            selected_model, X
                        )
                        
                        st.success(f"✅ {model_display_name} trained successfully!")
                        
                        # Clustering metrics
                        st.markdown("### 📊 Clustering Results")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Number of Clusters", results['metrics']['n_clusters'])
                        with col2:
                            if 'silhouette' in results['metrics']:
                                st.metric("Silhouette Score", f"{results['metrics']['silhouette']:.4f}")
                        with col3:
                            st.metric("Samples", results['metrics']['n_samples'])
                        
                        # Cluster sizes
                        st.markdown("### 📈 Cluster Distribution")
                        cluster_df = pd.DataFrame(
                            list(results['cluster_sizes'].items()),
                            columns=['Cluster', 'Size']
                        ).sort_values('Cluster')
                        st.bar_chart(cluster_df.set_index('Cluster'))
                        
                        # Show cluster labels
                        st.markdown("### 🏷️ Cluster Assignments")
                        df_with_clusters = df[selected].copy()
                        df_with_clusters['Cluster'] = results['labels']
                        st.dataframe(df_with_clusters.head(20), use_container_width=True)
                    
                    elif task_type == 'dimensionality_reduction':
                        # Dimensionality reduction
                        X = df[selected].dropna()
                        
                        results = trainer.train_dimensionality_reduction(
                            selected_model, X
                        )
                        
                        st.success(f"✅ {model_display_name} trained successfully!")
                        
                        # Reduction metrics
                        st.markdown("### 📊 Dimensionality Reduction Results")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Original Features", results['metrics']['original_features'])
                        with col2:
                            st.metric("Reduced Components", results['metrics']['n_components'])
                        
                        if 'explained_variance' in results['metrics']:
                            st.metric("Explained Variance", f"{results['metrics']['explained_variance']:.2%}")
                        
                        # Visualize reduced data (2D or 3D)
                        st.markdown("### 📈 Reduced Data Visualization")
                        X_reduced = results['X_transformed']
                        
                        if X_reduced.shape[1] >= 2:
                            import plotly.express as px
                            reduced_df = pd.DataFrame(
                                X_reduced[:, :2],
                                columns=['Component 1', 'Component 2']
                            )
                            fig = px.scatter(
                                reduced_df,
                                x='Component 1',
                                y='Component 2',
                                title=f'{model_display_name} - 2D Projection'
                            )
                            st.plotly_chart(fig, use_container_width=True)
                    
                    else:
                        st.info(f"⚠️ {task_type.replace('_', ' ').title()} training not yet implemented")
                        
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
        
        else:  # AutoML mode
            with st.spinner(f"🔄 Training all {len(available_models)} models... This may take a minute"):
                try:
                    if task_type in ['regression', 'classification']:
                        trainer = MLTrainer()
                        X_train, X_test, y_train, y_test, scaler = trainer.prepare_data(
                            df, target, selected
                        )
                        
                        automl = AutoML(n_jobs=2)
                        results = automl.train_all_models(
                            task_type, X_train, y_train, X_test, y_test
                        )
                        
                        st.success(f"✅ Trained {len(results)} models successfully!")
                        
                        # Model comparison
                        st.markdown("### 📊 Model Comparison")
                        sort_metric = 'r2' if task_type == 'regression' else 'accuracy'
                        comparison_df = automl.get_comparison_table(sort_by=sort_metric)
                        st.dataframe(comparison_df, use_container_width=True)
                        
                        # Best model
                        best = automl.get_best_model(metric=sort_metric)
                        if best:
                            st.markdown("### 🏆 Best Model")
                            if task_type == 'regression':
                                st.info(f"**{best['model_info']['name']}** - R² Score: {best['test_metrics']['r2']:.4f}")
                            else:
                                st.info(f"**{best['model_info']['name']}** - Accuracy: {best['test_metrics']['accuracy']:.4f}")
                    
                    elif task_type == 'clustering':
                        # AutoML for clustering
                        trainer = MLTrainer()
                        X = df[selected].dropna()
                        
                        # Train all clustering models
                        all_results = {}
                        for model_key in available_models.keys():
                            try:
                                result = trainer.train_clustering_model(model_key, X)
                                all_results[model_key] = result
                            except Exception as e:
                                st.warning(f"⚠️ {available_models[model_key]['name']} failed: {str(e)}")
                        
                        if all_results:
                            st.success(f"✅ Trained {len(all_results)} clustering models successfully!")
                            
                            # Model comparison
                            st.markdown("### 📊 Model Comparison")
                            comparison_data = []
                            for model_key, result in all_results.items():
                                row = {
                                    'Model': available_models[model_key]['name'],
                                    'Clusters': result['metrics']['n_clusters'],
                                    'Samples': result['metrics']['n_samples']
                                }
                                if 'silhouette' in result['metrics']:
                                    row['Silhouette Score'] = f"{result['metrics']['silhouette']:.4f}"
                                if 'davies_bouldin' in result['metrics']:
                                    row['Davies-Bouldin'] = f"{result['metrics']['davies_bouldin']:.4f}"
                                comparison_data.append(row)
                            
                            comparison_df = pd.DataFrame(comparison_data)
                            st.dataframe(comparison_df, use_container_width=True)
                            
                            # Best model (highest silhouette score)
                            best_model = None
                            best_score = -1
                            for model_key, result in all_results.items():
                                if 'silhouette' in result['metrics']:
                                    if result['metrics']['silhouette'] > best_score:
                                        best_score = result['metrics']['silhouette']
                                        best_model = (model_key, result)
                            
                            if best_model:
                                st.markdown("### 🏆 Best Model")
                                st.info(f"**{available_models[best_model[0]]['name']}** - Silhouette Score: {best_score:.4f}")
                    
                    elif task_type == 'dimensionality_reduction':
                        # AutoML for dimensionality reduction
                        trainer = MLTrainer()
                        X = df[selected].dropna()
                        
                        # Train all dimensionality reduction models
                        all_results = {}
                        for model_key in available_models.keys():
                            try:
                                result = trainer.train_dimensionality_reduction(model_key, X)
                                all_results[model_key] = result
                            except Exception as e:
                                st.warning(f"⚠️ {available_models[model_key]['name']} failed: {str(e)}")
                        
                        if all_results:
                            st.success(f"✅ Trained {len(all_results)} dimensionality reduction models successfully!")
                            
                            # Model comparison
                            st.markdown("### 📊 Model Comparison")
                            comparison_data = []
                            for model_key, result in all_results.items():
                                row = {
                                    'Model': available_models[model_key]['name'],
                                    'Original Features': result['metrics']['original_features'],
                                    'Components': result['metrics']['n_components']
                                }
                                if 'explained_variance' in result['metrics']:
                                    row['Explained Variance'] = f"{result['metrics']['explained_variance']:.2%}"
                                comparison_data.append(row)
                            
                            comparison_df = pd.DataFrame(comparison_data)
                            st.dataframe(comparison_df, use_container_width=True)
                            
                            # Best model (highest explained variance for PCA-like methods)
                            best_model = None
                            best_variance = 0
                            for model_key, result in all_results.items():
                                if 'explained_variance' in result['metrics']:
                                    if result['metrics']['explained_variance'] > best_variance:
                                        best_variance = result['metrics']['explained_variance']
                                        best_model = (model_key, result)
                            
                            if best_model:
                                st.markdown("### 🏆 Best Model (by Explained Variance)")
                                st.info(f"**{available_models[best_model[0]]['name']}** - Explained Variance: {best_variance:.2%}")
                    
                    else:
                        st.info(f"⚠️ AutoML for {task_type.replace('_', ' ')} not yet implemented")
                        
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
                    
            st.info("💡 Tip: Make sure your data doesn't have missing values")


def render_reports_tab():
    """Enhanced Reports & Export tab with AI-powered report generation."""
    st.header("📑 Reports & Export")
    
    if st.session_state.df is None:
        st.info("📑 Upload data first to generate reports")
        return
    
    df = st.session_state.df
    
    # Report type selector
    report_type = st.radio(
        "Choose Export Type:",
        ["📄 Data Export (CSV)", "📊 Professional Reports (PDF/PowerPoint/HTML)", "🤖 AI Insights Report"],
        horizontal=False
    )
    
    st.markdown("---")
    
    if report_type == "📄 Data Export (CSV)":
        st.markdown("### 📥 Export Processed Data")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📥 Export CSV", type="primary", use_container_width=True):
                csv_data = export_to_csv(df)
                st.download_button(
                    "📥 Download CSV",
                    csv_data,
                    "processed_data.csv",
                    "text/csv",
                    use_container_width=True
                )
                st.success("✅ Ready to download!")
        
        with col2:
            info = get_dataset_info(df)
            st.metric("Total Rows", f"{info['rows']:,}")
            st.metric("Total Columns", info['columns'])
    
    elif report_type == "📊 Professional Reports (PDF/PowerPoint/HTML)":
        if AI_FEATURES_AVAILABLE:
            st.markdown("### 📊 Generate Professional Report")
            
            # Report format selector
            format_choice = st.selectbox(
                "Select Report Format",
                ["PDF Report", "PowerPoint Presentation", "Interactive HTML Report"]
            )
            
            if st.button(f"📄 Generate {format_choice}", type="primary", use_container_width=True):
                with st.spinner(f"🔄 Generating {format_choice}..."):
                    try:
                        report_gen = ReportGenerator()
                        
                        # Prepare data summary
                        info = get_dataset_info(df)
                        data_summary = {
                            'n_rows': info['rows'],
                            'n_columns': info['columns'],
                            'missing_values': df.isnull().sum().sum(),
                            'n_numeric': len(df.select_dtypes(include=['number']).columns),
                            'n_categorical': len(df.select_dtypes(include=['object', 'category']).columns)
                        }
                        
                        # Generate insights
                        ai_engine = AIInsightsEngine()
                        insights = ai_engine.generate_insights(df)
                        
                        if format_choice == "PDF Report":
                            pdf_bytes = report_gen.generate_pdf_report(df, data_summary, [], insights)
                            st.download_button(
                                "📥 Download PDF Report",
                                pdf_bytes,
                                "data_science_report.pdf",
                                "application/pdf",
                                use_container_width=True
                            )
                            st.success("✅ PDF Report generated!")
                        
                        elif format_choice == "PowerPoint Presentation":
                            pptx_bytes = report_gen.generate_pptx_report(df, data_summary, [], None)
                            st.download_button(
                                "📥 Download PowerPoint",
                                pptx_bytes,
                                "data_science_presentation.pptx",
                                "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                                use_container_width=True
                            )
                            st.success("✅ PowerPoint generated!")
                        
                        else:  # HTML Report
                            html_report = report_gen.generate_html_report(df, data_summary, [], insights)
                            
                            # Preview
                            with st.expander("👁️ Preview Report"):
                                st.components.v1.html(html_report, height=600, scrolling=True)
                            
                            st.download_button(
                                "📥 Download HTML Report",
                                html_report,
                                "data_science_report.html",
                                "text/html",
                                use_container_width=True
                            )
                            st.success("✅ HTML Report generated!")
                    
                    except Exception as e:
                        st.error(f"❌ Error generating report: {str(e)}")
        else:
            st.warning("⚠️ Report generation features not available. Install required packages.")
    
    else:  # AI Insights Report
        st.markdown("### 🤖 AI-Powered Insights Report")
        
        if AI_FEATURES_AVAILABLE:
            if st.button("🤖 Generate AI Insights", type="primary", use_container_width=True):
                with st.spinner("🤖 AI analyzing your data..."):
                    try:
                        ai_engine = AIInsightsEngine()
                        profiler = SmartDataProfiler()
                        
                        # Generate comprehensive analysis
                        insights = ai_engine.generate_insights(df)
                        profile = profiler.generate_profile_report(df)
                        correlations = ai_engine.identify_correlations(df)
                        recommendations = ai_engine.recommend_cleaning_steps(df)
                        
                        # Display results
                        st.markdown("### 📊 Data Summary")
                        st.info(insights[0] if insights else "No summary available")
                        
                        st.markdown("### 🎯 Key Insights")
                        for i, insight in enumerate(insights[1:], 1):
                            st.success(f"**{i}.** {insight}")
                        
                        # Data Quality
                        st.markdown("### 📈 Data Quality")
                        quality = profile['quality_score']
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Overall Score", f"{quality['overall']:.0f}%", quality['level'])
                        with col2:
                            st.metric("Completeness", f"{quality['completeness']:.0f}%")
                        with col3:
                            st.metric("Uniqueness", f"{quality['uniqueness']:.0f}%")
                        with col4:
                            st.metric("Quality Level", quality['level'])
                        
                        # Correlations
                        if correlations:
                            st.markdown("### 🔗 Strong Correlations")
                            for corr in correlations[:5]:
                                st.write(f"• **{corr['feature1']}** ↔️ **{corr['feature2']}**: {corr['correlation']:.3f} ({corr['strength']})")
                        
                        # Recommendations
                        st.markdown("### 💡 Recommendations")
                        for i, rec in enumerate(recommendations, 1):
                            st.info(f"• {rec}")
                    
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
        else:
            st.warning("⚠️ AI features not available. Install required packages.")              


def main():
    """Main app."""
    st.set_page_config(
        page_title="Data Science Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    init_session_state()
    
    # Simple header
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title("📊 Data Science Dashboard")
        st.markdown("Explore, visualize, and analyze your data")
    with col2:
        # Status indicator
        if st.session_state.df is not None:
            st.success(f"✅ Data Loaded\n{len(st.session_state.df)} rows")
        else:
            st.info("📁 No Data\nLoad dataset to start")
    
    st.markdown("---")
    
    render_sidebar()
    
    # Progress indicator
    if st.session_state.df is not None:
        st.progress(0.5, text="📊 Data loaded - Ready to analyze!")
    
    # Simple tabs
    tabs = st.tabs([
        "🏠 Home", 
        "📊 Upload Data", 
        "🔍 Explore (EDA)", 
        "📈 Visualize", 
        "🤖 ML Lab", 
        "📑 Export",
        "⚡ Performance"
    ])
    
    with tabs[0]:
        render_home_tab()
    with tabs[1]:
        render_upload_tab()
    with tabs[2]:
        render_eda_tab()
    with tabs[3]:
        render_visualize_tab()
    with tabs[4]:
        render_ml_tab()
    with tabs[5]:
        render_reports_tab()
    with tabs[6]:
        from src.performance import create_performance_dashboard
        create_performance_dashboard()
    
    # Footer with author information
    st.markdown("---")
    footer_col1, footer_col2, footer_col3 = st.columns([1, 2, 1])
    
    with footer_col2:
        st.markdown("""
        <div style="text-align: center; padding: 1rem;">
            <p style="color: #666; font-size: 0.9rem;">
                Built with ❤️ by <strong>Vickram</strong>
            </p>
            <p style="font-size: 0.85rem;">
                <a href="https://github.com/Vickram07" target="_blank" style="text-decoration: none; margin: 0 10px;">
                    <img src="https://img.shields.io/badge/GitHub-Vickram07-181717?style=flat-square&logo=github" alt="GitHub">
                </a>
                <a href="https://linkedin.com/in/vickramv" target="_blank" style="text-decoration: none; margin: 0 10px;">
                    <img src="https://img.shields.io/badge/LinkedIn-vickramv-0A66C2?style=flat-square&logo=linkedin" alt="LinkedIn">
                </a>
            </p>
            <p style="color: #888; font-size: 0.8rem;">
                Data Science Dashboard • 60+ ML Models • 50+ Visualizations
            </p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

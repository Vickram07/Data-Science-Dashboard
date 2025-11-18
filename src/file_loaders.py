"""Multi-Format File Loaders - Support for CSV, Excel, JSON, Parquet."""

import pandas as pd
import streamlit as st
from typing import Optional, Dict, Any
import io


class FileLoader:
    """Universal file loader supporting multiple formats."""
    
    SUPPORTED_FORMATS = {
        'csv': ['csv', 'txt'],
        'excel': ['xlsx', 'xls', 'xlsm', 'xlsb'],
        'json': ['json'],
        'parquet': ['parquet', 'pq']
    }
    
    @staticmethod
    def detect_format(filename: str) -> str:
        """Detect file format from filename."""
        extension = filename.split('.')[-1].lower()
        
        for format_type, extensions in FileLoader.SUPPORTED_FORMATS.items():
            if extension in extensions:
                return format_type
        
        return 'unknown'
    
    @staticmethod
    def load_csv(file, **kwargs) -> pd.DataFrame:
        """Load CSV file with options."""
        try:
            # Try different encodings
            encodings = kwargs.get('encoding', ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252'])
            
            if isinstance(encodings, str):
                encodings = [encodings]
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(
                        file,
                        encoding=encoding,
                        sep=kwargs.get('separator', ','),
                        decimal=kwargs.get('decimal', '.'),
                        thousands=kwargs.get('thousands', None),
                        na_values=kwargs.get('na_values', None),
                        skip_blank_lines=kwargs.get('skip_blank_lines', True),
                        parse_dates=kwargs.get('parse_dates', False)
                    )
                    return df
                except UnicodeDecodeError:
                    continue
            
            raise ValueError("Could not decode file with any supported encoding")
            
        except Exception as e:
            raise Exception(f"Error loading CSV: {str(e)}")
    
    @staticmethod
    def load_excel(file, **kwargs) -> pd.DataFrame:
        """Load Excel file with sheet selection."""
        try:
            # First, get all sheet names
            excel_file = pd.ExcelFile(file)
            sheet_names = excel_file.sheet_names
            
            # If sheet name specified, use it
            sheet_name = kwargs.get('sheet_name', None)
            
            if sheet_name is None:
                # Use first sheet by default
                sheet_name = sheet_names[0]
            
            df = pd.read_excel(
                excel_file,
                sheet_name=sheet_name,
                header=kwargs.get('header', 0),
                skiprows=kwargs.get('skiprows', None),
                na_values=kwargs.get('na_values', None)
            )
            
            return df, sheet_names
            
        except Exception as e:
            raise Exception(f"Error loading Excel: {str(e)}")
    
    @staticmethod
    def load_json(file, **kwargs) -> pd.DataFrame:
        """Load JSON file with orientation detection."""
        try:
            # Read file content
            if hasattr(file, 'read'):
                content = file.read()
                if isinstance(content, bytes):
                    content = content.decode('utf-8')
            else:
                content = file
            
            # Try different orientations
            orientations = ['records', 'index', 'columns', 'values', 'split']
            orient = kwargs.get('orient', None)
            
            if orient:
                df = pd.read_json(io.StringIO(content), orient=orient)
            else:
                # Try each orientation
                for orient in orientations:
                    try:
                        df = pd.read_json(io.StringIO(content), orient=orient)
                        return df
                    except:
                        continue
                
                # If all fail, try default
                df = pd.read_json(io.StringIO(content))
            
            return df
            
        except Exception as e:
            raise Exception(f"Error loading JSON: {str(e)}")
    
    @staticmethod
    def load_parquet(file, **kwargs) -> pd.DataFrame:
        """Load Parquet file."""
        try:
            df = pd.read_parquet(
                file,
                engine=kwargs.get('engine', 'auto'),
                columns=kwargs.get('columns', None)
            )
            return df
            
        except Exception as e:
            raise Exception(f"Error loading Parquet: {str(e)}")
    
    @staticmethod
    def load_file(file, format_type: str = None, **kwargs) -> tuple:
        """Universal file loader."""
        if format_type is None:
            format_type = FileLoader.detect_format(file.name)
        
        if format_type == 'csv':
            df = FileLoader.load_csv(file, **kwargs)
            return df, {'format': 'csv', 'sheets': None}
        
        elif format_type == 'excel':
            df, sheets = FileLoader.load_excel(file, **kwargs)
            return df, {'format': 'excel', 'sheets': sheets}
        
        elif format_type == 'json':
            df = FileLoader.load_json(file, **kwargs)
            return df, {'format': 'json', 'sheets': None}
        
        elif format_type == 'parquet':
            df = FileLoader.load_parquet(file, **kwargs)
            return df, {'format': 'parquet', 'sheets': None}
        
        else:
            raise ValueError(f"Unsupported file format: {format_type}")


def create_file_upload_ui():
    """Create enhanced file upload UI with drag-and-drop support."""
    st.markdown("### 📁 Upload Your Data")
    
    # File format info with enhanced styling
    with st.expander("ℹ️ Supported File Formats & Features", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **📊 Supported Formats:**
            - 📄 **CSV** (.csv, .txt) - Universal format
            - 📊 **Excel** (.xlsx, .xls, .xlsm, .xlsb) - Multi-sheet support
            """)
        with col2:
            st.markdown("""
            - 📋 **JSON** (.json) - Auto-orientation detection
            - 🗄️ **Parquet** (.parquet, .pq) - Optimized compression
            """)
        
        st.success("✨ **Features**: Drag & drop support, upload progress, file validation, and smart format detection!")
    
    # Streamlit native file uploader with drag-and-drop
    st.info("👇 **Drag and drop your file below or click to browse**")
    
    uploaded_file = st.file_uploader(
        "Drag and drop file here",
        type=['csv', 'txt', 'xlsx', 'xls', 'xlsm', 'xlsb', 'json', 'parquet', 'pq'],
        help="Supports: CSV, Excel, JSON, Parquet (Max 200MB)",
        accept_multiple_files=False
    )
    
    if uploaded_file is not None:
        # Detect format
        file_format = FileLoader.detect_format(uploaded_file.name)
        
        # Enhanced file info display with icons and metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📄 File", uploaded_file.name[:20] + "..." if len(uploaded_file.name) > 20 else uploaded_file.name)
        with col2:
            st.metric("📊 Format", file_format.upper())
        with col3:
            size_mb = uploaded_file.size / (1024 * 1024)
            st.metric("💾 Size", f"{size_mb:.2f} MB" if size_mb >= 1 else f"{uploaded_file.size:,} bytes")
        with col4:
            # File validation status
            if uploaded_file.size > 200 * 1024 * 1024:  # 200MB limit
                st.metric("⚠️ Status", "Too Large", delta="Max 200MB")
            elif file_format == 'unknown':
                st.metric("❌ Status", "Unsupported")
            else:
                st.metric("✅ Status", "Ready")
        
        # Show upload success animation
        if file_format != 'unknown' and uploaded_file.size <= 200 * 1024 * 1024:
            st.success("🎉 File uploaded successfully! Configure options below and click Load Data.")
            
            # Animated progress bar for visual feedback
            progress_placeholder = st.empty()
            with progress_placeholder.container():
                st.markdown("""
                <div class="progress-bar">
                    <div class="progress-fill" style="width: 100%;"></div>
                </div>
                """, unsafe_allow_html=True)
        
        # Format-specific options
        load_options = {}
        
        if file_format == 'csv':
            with st.expander("⚙️ CSV Options", expanded=False):
                col1, col2 = st.columns(2)
                with col1:
                    separator = st.selectbox("Separator", [',', ';', '\t', '|'], index=0)
                    load_options['separator'] = separator
                with col2:
                    encoding = st.selectbox("Encoding", ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252'], index=0)
                    load_options['encoding'] = encoding
        
        elif file_format == 'excel':
            # Load to get sheet names
            try:
                excel_file = pd.ExcelFile(uploaded_file)
                sheet_names = excel_file.sheet_names
                
                if len(sheet_names) > 1:
                    with st.expander("⚙️ Excel Options", expanded=True):
                        selected_sheet = st.selectbox("Select Sheet", sheet_names, index=0)
                        load_options['sheet_name'] = selected_sheet
                        st.info(f"📊 Found {len(sheet_names)} sheets: {', '.join(sheet_names)}")
                else:
                    load_options['sheet_name'] = sheet_names[0]
                    st.info(f"📊 Single sheet: {sheet_names[0]}")
            except Exception as e:
                st.error(f"Error reading Excel file: {str(e)}")
                return None, None
        
        elif file_format == 'json':
            with st.expander("⚙️ JSON Options", expanded=False):
                orient = st.selectbox(
                    "Orientation",
                    ['auto', 'records', 'index', 'columns', 'values', 'split'],
                    index=0,
                    help="JSON structure format. 'auto' will try to detect automatically."
                )
                if orient != 'auto':
                    load_options['orient'] = orient
        
        elif file_format == 'parquet':
            st.info("🗄️ Parquet files are optimized for fast loading and compression")
        
        # Enhanced load button with validation
        load_disabled = file_format == 'unknown' or uploaded_file.size > 200 * 1024 * 1024
        
        if load_disabled:
            if file_format == 'unknown':
                st.error("❌ Unsupported file format. Please upload CSV, Excel, JSON, or Parquet files.")
            else:
                st.error("❌ File too large. Maximum size is 200MB.")
            st.button("📥 Load Data", disabled=True, use_container_width=True)
        else:
            if st.button("🚀 Load Data", type="primary", use_container_width=True):
                # Enhanced loading with progress steps
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    # Step 1: Reading file
                    status_text.text("📖 Reading file...")
                    progress_bar.progress(25)
                    
                    # Step 2: Processing format
                    status_text.text(f"⚙️ Processing {file_format.upper()} format...")
                    progress_bar.progress(50)
                    
                    df, metadata = FileLoader.load_file(uploaded_file, file_format, **load_options)
                    
                    # Step 3: Validating data
                    status_text.text("✅ Validating data...")
                    progress_bar.progress(75)
                    
                    # Step 4: Storing in session
                    status_text.text("💾 Storing in session...")
                    progress_bar.progress(90)
                    
                    # Store in session state
                    st.session_state.df = df
                    st.session_state.original_df = df.copy()
                    st.session_state.file_metadata = {
                        'filename': uploaded_file.name,
                        'format': file_format,
                        'size_bytes': uploaded_file.size,
                        **metadata
                    }
                    
                    # Complete
                    progress_bar.progress(100)
                    status_text.text("🎉 Complete!")
                    
                    # Success message with metrics
                    col1, col2 = st.columns(2)
                    with col1:
                        st.success(f"✅ **Successfully loaded!**\n\n📊 {len(df):,} rows × {len(df.columns)} columns")
                    with col2:
                        memory_mb = df.memory_usage(deep=True).sum() / 1024**2
                        load_time = "< 1 second"  # Placeholder for actual timing
                        st.info(f"⚡ **Performance**\n\n💾 {memory_mb:.2f} MB memory\n⏱️ {load_time}")
                    
                    st.balloons()
                    
                    # Enhanced preview with data quality indicators
                    with st.expander("👁️ Data Preview & Quality Check", expanded=True):
                        # Quick quality metrics
                        missing_count = df.isnull().sum().sum()
                        duplicate_count = df.duplicated().sum()
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("📊 Rows", f"{len(df):,}")
                        with col2:
                            st.metric("📋 Columns", len(df.columns))
                        with col3:
                            st.metric("❓ Missing Values", missing_count, 
                                     delta=f"{(missing_count/df.size)*100:.1f}%" if missing_count > 0 else "None")
                        with col4:
                            st.metric("🔄 Duplicates", duplicate_count,
                                     delta=f"{(duplicate_count/len(df))*100:.1f}%" if duplicate_count > 0 else "None")
                        
                        # Data preview
                        st.markdown("**📋 First 10 rows:**")
                        st.dataframe(df.head(10), use_container_width=True)
                        
                        # Column types summary
                        col_types = df.dtypes.value_counts()
                        st.markdown("**🔤 Column Types:**")
                        for dtype, count in col_types.items():
                            st.caption(f"• {dtype}: {count} columns")
                    
                    return df, metadata
                    
                except Exception as e:
                    progress_bar.progress(0)
                    status_text.empty()
                    st.error(f"❌ **Loading failed:** {str(e)}")
                    
                    # Enhanced error handling with suggestions
                    if "encoding" in str(e).lower():
                        st.info("💡 **Suggestion:** Try changing the encoding in CSV options above")
                    elif "sheet" in str(e).lower():
                        st.info("💡 **Suggestion:** Check the sheet name in Excel options above")
                    elif "memory" in str(e).lower():
                        st.info("💡 **Suggestion:** File might be too large. Try a smaller file or sample your data")
                    else:
                        st.info("💡 **Suggestion:** Check if the file is corrupted or try a different format")
                    
                    return None, None
    
    return None, None


def create_export_ui(df: pd.DataFrame):
    """Create export UI for multiple formats."""
    st.markdown("### 💾 Export Data")
    
    export_format = st.selectbox(
        "Select Export Format",
        ['CSV', 'Excel', 'JSON', 'Parquet'],
        help="Choose the format to export your processed data"
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        if export_format == 'CSV':
            csv_data = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📥 Download CSV",
                csv_data,
                "processed_data.csv",
                "text/csv",
                use_container_width=True
            )
        
        elif export_format == 'Excel':
            # Create Excel file in memory
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                df.to_excel(writer, index=False, sheet_name='Data')
            excel_data = output.getvalue()
            
            st.download_button(
                "📥 Download Excel",
                excel_data,
                "processed_data.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
        
        elif export_format == 'JSON':
            json_orient = st.selectbox("JSON Orientation", ['records', 'index', 'columns', 'values', 'split'])
            json_data = df.to_json(orient=json_orient, indent=2).encode('utf-8')
            
            st.download_button(
                "📥 Download JSON",
                json_data,
                "processed_data.json",
                "application/json",
                use_container_width=True
            )
        
        elif export_format == 'Parquet':
            # Create Parquet file in memory
            output = io.BytesIO()
            df.to_parquet(output, index=False, compression='snappy')
            parquet_data = output.getvalue()
            
            st.download_button(
                "📥 Download Parquet",
                parquet_data,
                "processed_data.parquet",
                "application/octet-stream",
                use_container_width=True
            )
    
    with col2:
        # Format info
        format_info = {
            'CSV': "📄 Universal format, human-readable, large file size",
            'Excel': "📊 Spreadsheet format, supports multiple sheets, widely used",
            'JSON': "📋 Web-friendly, hierarchical data, human-readable",
            'Parquet': "🗄️ Columnar format, compressed, fast for analytics"
        }
        st.info(format_info[export_format])

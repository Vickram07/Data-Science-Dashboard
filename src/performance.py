"""Performance Optimization Module - Caching, Sampling, and Memory Management."""

import pandas as pd
import numpy as np
import streamlit as st
from functools import wraps
import time
import psutil
import os


class DataSampler:
    """Smart data sampling for large datasets."""
    
    @staticmethod
    def should_sample(df: pd.DataFrame, threshold: int = 100000) -> bool:
        """Check if dataset should be sampled."""
        return len(df) > threshold
    
    @staticmethod
    def sample_data(df: pd.DataFrame, n_samples: int = 100000, method: str = 'random') -> pd.DataFrame:
        """Sample data using various strategies."""
        if len(df) <= n_samples:
            return df
        
        if method == 'random':
            return df.sample(n=n_samples, random_state=42)
        
        elif method == 'stratified':
            # Try to maintain class distribution if target column exists
            # For now, use random sampling
            return df.sample(n=n_samples, random_state=42)
        
        elif method == 'systematic':
            # Every nth row
            step = len(df) // n_samples
            return df.iloc[::step][:n_samples]
        
        elif method == 'first':
            return df.head(n_samples)
        
        elif method == 'last':
            return df.tail(n_samples)
        
        else:
            return df.sample(n=n_samples, random_state=42)
    
    @staticmethod
    def get_sampling_info(original_size: int, sampled_size: int) -> dict:
        """Get information about sampling."""
        return {
            'original_size': original_size,
            'sampled_size': sampled_size,
            'reduction_pct': ((original_size - sampled_size) / original_size) * 100,
            'is_sampled': original_size > sampled_size
        }


class MemoryOptimizer:
    """Memory usage optimization utilities."""
    
    @staticmethod
    def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
        """Optimize dataframe dtypes to reduce memory usage."""
        df_optimized = df.copy()
        
        # Optimize numeric columns
        for col in df_optimized.select_dtypes(include=['int']).columns:
            col_min = df_optimized[col].min()
            col_max = df_optimized[col].max()
            
            if col_min >= 0:
                # Unsigned integers
                if col_max < 255:
                    df_optimized[col] = df_optimized[col].astype(np.uint8)
                elif col_max < 65535:
                    df_optimized[col] = df_optimized[col].astype(np.uint16)
                elif col_max < 4294967295:
                    df_optimized[col] = df_optimized[col].astype(np.uint32)
            else:
                # Signed integers
                if col_min > np.iinfo(np.int8).min and col_max < np.iinfo(np.int8).max:
                    df_optimized[col] = df_optimized[col].astype(np.int8)
                elif col_min > np.iinfo(np.int16).min and col_max < np.iinfo(np.int16).max:
                    df_optimized[col] = df_optimized[col].astype(np.int16)
                elif col_min > np.iinfo(np.int32).min and col_max < np.iinfo(np.int32).max:
                    df_optimized[col] = df_optimized[col].astype(np.int32)
        
        # Optimize float columns
        for col in df_optimized.select_dtypes(include=['float']).columns:
            df_optimized[col] = df_optimized[col].astype(np.float32)
        
        # Convert object columns with few unique values to category
        for col in df_optimized.select_dtypes(include=['object']).columns:
            num_unique = df_optimized[col].nunique()
            num_total = len(df_optimized[col])
            
            if num_unique / num_total < 0.5:  # Less than 50% unique values
                df_optimized[col] = df_optimized[col].astype('category')
        
        return df_optimized
    
    @staticmethod
    def get_memory_usage(df: pd.DataFrame) -> dict:
        """Get detailed memory usage information."""
        memory_bytes = df.memory_usage(deep=True).sum()
        memory_mb = memory_bytes / 1024**2
        memory_gb = memory_bytes / 1024**3
        
        # Get per-column memory
        column_memory = df.memory_usage(deep=True).to_dict()
        column_memory_mb = {k: v / 1024**2 for k, v in column_memory.items()}
        
        return {
            'total_bytes': memory_bytes,
            'total_mb': memory_mb,
            'total_gb': memory_gb,
            'per_column_mb': column_memory_mb,
            'rows': len(df),
            'columns': len(df.columns),
            'bytes_per_row': memory_bytes / len(df) if len(df) > 0 else 0
        }
    
    @staticmethod
    def get_system_memory() -> dict:
        """Get system memory information."""
        memory = psutil.virtual_memory()
        
        return {
            'total_gb': memory.total / 1024**3,
            'available_gb': memory.available / 1024**3,
            'used_gb': memory.used / 1024**3,
            'percent_used': memory.percent,
            'process_memory_mb': psutil.Process(os.getpid()).memory_info().rss / 1024**2
        }


class CacheManager:
    """Streamlit cache management utilities."""
    
    @staticmethod
    def clear_all_caches():
        """Clear all Streamlit caches."""
        st.cache_data.clear()
        st.cache_resource.clear()
    
    @staticmethod
    def get_cache_stats() -> dict:
        """Get cache statistics (placeholder for future implementation)."""
        return {
            'data_cache_size': 'N/A',
            'resource_cache_size': 'N/A',
            'note': 'Cache statistics not available in current Streamlit version'
        }


def performance_monitor(func):
    """Decorator to monitor function performance."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        start_memory = psutil.Process(os.getpid()).memory_info().rss / 1024**2
        
        result = func(*args, **kwargs)
        
        end_time = time.time()
        end_memory = psutil.Process(os.getpid()).memory_info().rss / 1024**2
        
        execution_time = end_time - start_time
        memory_delta = end_memory - start_memory
        
        # Store in session state for display
        if 'performance_logs' not in st.session_state:
            st.session_state.performance_logs = []
        
        st.session_state.performance_logs.append({
            'function': func.__name__,
            'execution_time': execution_time,
            'memory_delta_mb': memory_delta,
            'timestamp': time.time()
        })
        
        return result
    
    return wrapper


@st.cache_data(ttl=3600)
def cached_data_load(file_path: str) -> pd.DataFrame:
    """Cached data loading function."""
    return pd.read_csv(file_path)


@st.cache_data(ttl=1800)
def cached_computation(df: pd.DataFrame, operation: str):
    """Cache expensive computations."""
    if operation == 'describe':
        return df.describe()
    elif operation == 'corr':
        return df.corr()
    elif operation == 'value_counts':
        return {col: df[col].value_counts() for col in df.columns}
    else:
        return None


class ParallelProcessor:
    """Parallel processing utilities."""
    
    @staticmethod
    def parallel_apply(df: pd.DataFrame, func, n_jobs: int = -1):
        """Apply function in parallel (placeholder for future implementation)."""
        # For now, use standard apply
        # In future, can use multiprocessing or joblib
        return df.apply(func)
    
    @staticmethod
    def get_optimal_workers() -> int:
        """Get optimal number of workers based on CPU count."""
        cpu_count = psutil.cpu_count(logical=False) or 1
        return max(1, cpu_count - 1)  # Leave one core free


def create_performance_dashboard():
    """Create performance monitoring dashboard."""
    st.markdown("### ⚡ Performance Monitor")
    
    # System Memory
    sys_mem = MemoryOptimizer.get_system_memory()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total RAM", f"{sys_mem['total_gb']:.1f} GB")
    with col2:
        st.metric("Available", f"{sys_mem['available_gb']:.1f} GB")
    with col3:
        st.metric("Used", f"{sys_mem['percent_used']:.1f}%")
    with col4:
        st.metric("Process", f"{sys_mem['process_memory_mb']:.0f} MB")
    
    # Dataset Memory
    if st.session_state.df is not None:
        st.markdown("#### 📊 Dataset Memory Usage")
        mem_info = MemoryOptimizer.get_memory_usage(st.session_state.df)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Size", f"{mem_info['total_mb']:.2f} MB")
        with col2:
            st.metric("Rows", f"{mem_info['rows']:,}")
        with col3:
            st.metric("Per Row", f"{mem_info['bytes_per_row']:.0f} bytes")
        
        # Optimization suggestion
        if mem_info['total_mb'] > 100:
            st.warning("⚠️ Large dataset detected. Consider optimizing data types or sampling.")
            
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("🔧 Optimize Data Types", use_container_width=True):
                    with st.spinner("Optimizing..."):
                        original_size = mem_info['total_mb']
                        st.session_state.df = MemoryOptimizer.optimize_dtypes(st.session_state.df)
                        new_mem = MemoryOptimizer.get_memory_usage(st.session_state.df)
                        savings = original_size - new_mem['total_mb']
                        st.success(f"✅ Saved {savings:.2f} MB ({(savings/original_size)*100:.1f}%)")
                        st.rerun()
            
            with col_b:
                if st.button("📉 Sample Data", use_container_width=True):
                    sample_size = st.number_input("Sample size:", min_value=1000, max_value=len(st.session_state.df), value=min(100000, len(st.session_state.df)))
                    if st.button("Apply Sampling"):
                        st.session_state.df = DataSampler.sample_data(st.session_state.df, n_samples=sample_size)
                        st.success(f"✅ Sampled to {sample_size:,} rows")
                        st.rerun()
    
    # Cache Management
    st.markdown("#### 🗄️ Cache Management")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear All Caches", use_container_width=True):
            CacheManager.clear_all_caches()
            st.success("✅ All caches cleared!")
    
    with col2:
        st.info("💡 Clearing caches frees memory but may slow down next operations")
    
    # Performance Logs
    if 'performance_logs' in st.session_state and st.session_state.performance_logs:
        st.markdown("#### 📈 Recent Performance Logs")
        
        logs_df = pd.DataFrame(st.session_state.performance_logs[-10:])  # Last 10
        logs_df['execution_time'] = logs_df['execution_time'].apply(lambda x: f"{x:.3f}s")
        logs_df['memory_delta_mb'] = logs_df['memory_delta_mb'].apply(lambda x: f"{x:.2f} MB")
        
        st.dataframe(logs_df[['function', 'execution_time', 'memory_delta_mb']], use_container_width=True)
        
        if st.button("Clear Logs"):
            st.session_state.performance_logs = []
            st.rerun()

"""Rich Sample Dataset Gallery with metadata and previews."""

import pandas as pd
import numpy as np
import streamlit as st
from typing import Dict, List, Any
import io
import base64


class SampleDatasetGallery:
    """Gallery of curated sample datasets for learning and testing."""
    
    def __init__(self):
        self.datasets = self._create_dataset_catalog()
    
    def _create_dataset_catalog(self) -> Dict[str, Dict[str, Any]]:
        """Create catalog of sample datasets with rich metadata."""
        return {
            'iris': {
                'name': '🌸 Iris Flowers',
                'description': 'Classic machine learning dataset with flower measurements',
                'category': 'Classification',
                'difficulty': 'Beginner',
                'rows': 150,
                'columns': 5,
                'size_mb': 0.01,
                'use_cases': ['Classification', 'Clustering', 'Visualization'],
                'features': ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width', 'Species'],
                'target': 'Species',
                'missing_values': 0,
                'tags': ['flowers', 'biology', 'multiclass', 'clean'],
                'thumbnail': '🌸',
                'color': '#FF69B4',
                'learning_objectives': [
                    'Learn basic classification',
                    'Understand feature relationships',
                    'Practice data visualization'
                ]
            },
            'housing': {
                'name': '🏠 Boston Housing',
                'description': 'Real estate prices with neighborhood characteristics',
                'category': 'Regression',
                'difficulty': 'Intermediate',
                'rows': 506,
                'columns': 14,
                'size_mb': 0.05,
                'use_cases': ['Regression', 'AutoML Comparison', 'Price Prediction'],
                'features': ['Crime Rate', 'Zoning', 'Industry', 'River', 'NOX', 'Rooms', 'Age', 'Distance', 'Highways', 'Tax', 'Pupil-Teacher', 'Black', 'Lower Status'],
                'target': 'Median Value',
                'missing_values': 0,
                'tags': ['real-estate', 'economics', 'regression', 'clean'],
                'thumbnail': '🏠',
                'color': '#4CAF50',
                'learning_objectives': [
                    'Practice regression modeling',
                    'Understand feature importance',
                    'Learn price prediction'
                ]
            },
            'titanic': {
                'name': '🚢 Titanic Survival',
                'description': 'Passenger data from the Titanic disaster',
                'category': 'Classification',
                'difficulty': 'Intermediate',
                'rows': 891,
                'columns': 12,
                'size_mb': 0.08,
                'use_cases': ['Binary Classification', 'Data Quality Assessment', 'Model Explainability'],
                'features': ['Class', 'Sex', 'Age', 'Siblings/Spouses', 'Parents/Children', 'Ticket', 'Fare', 'Cabin', 'Embarked'],
                'target': 'Survived',
                'missing_values': 263,
                'tags': ['historical', 'binary-classification', 'missing-data', 'categorical'],
                'thumbnail': '🚢',
                'color': '#2196F3',
                'learning_objectives': [
                    'Handle missing data',
                    'Work with categorical features',
                    'Practice binary classification'
                ]
            },
            'sales': {
                'name': '📈 Sales Forecast',
                'description': 'Time series sales data for forecasting',
                'category': 'Time Series',
                'difficulty': 'Advanced',
                'rows': 1000,
                'columns': 8,
                'size_mb': 0.12,
                'use_cases': ['Time Series Analysis', 'Forecasting', 'Trend Analysis'],
                'features': ['Date', 'Product', 'Region', 'Sales', 'Marketing Spend', 'Season', 'Promotions'],
                'target': 'Sales',
                'missing_values': 45,
                'tags': ['time-series', 'business', 'forecasting', 'seasonal'],
                'thumbnail': '📈',
                'color': '#FF9800',
                'learning_objectives': [
                    'Learn time series analysis',
                    'Practice forecasting',
                    'Understand seasonality'
                ]
            },
            'customer_churn': {
                'name': '👥 Customer Churn',
                'description': 'Telecom customer retention analysis',
                'category': 'Classification',
                'difficulty': 'Intermediate',
                'rows': 7043,
                'columns': 21,
                'size_mb': 0.95,
                'use_cases': ['Churn Prediction', 'Customer Analytics', 'Business Intelligence'],
                'features': ['Demographics', 'Services', 'Account Info', 'Charges'],
                'target': 'Churn',
                'missing_values': 11,
                'tags': ['business', 'telecom', 'churn', 'imbalanced'],
                'thumbnail': '👥',
                'color': '#9C27B0',
                'learning_objectives': [
                    'Predict customer churn',
                    'Handle imbalanced data',
                    'Business impact analysis'
                ]
            },
            'ecommerce': {
                'name': '🛒 E-commerce Transactions',
                'description': 'Online shopping behavior and transactions',
                'category': 'Mixed Analysis',
                'difficulty': 'Advanced',
                'rows': 5000,
                'columns': 15,
                'size_mb': 0.75,
                'use_cases': ['Customer Segmentation', 'Market Basket Analysis', 'Revenue Optimization'],
                'features': ['Customer ID', 'Product Category', 'Purchase Amount', 'Session Duration', 'Device', 'Location'],
                'target': 'Multiple',
                'missing_values': 127,
                'tags': ['ecommerce', 'clustering', 'segmentation', 'mixed-types'],
                'thumbnail': '🛒',
                'color': '#607D8B',
                'learning_objectives': [
                    'Customer segmentation',
                    'Market basket analysis',
                    'Revenue optimization'
                ]
            }
        }
    
    def generate_sample_data(self, dataset_key: str) -> pd.DataFrame:
        """Generate sample data based on dataset specifications."""
        if dataset_key == 'iris':
            return self._generate_iris_data()
        elif dataset_key == 'housing':
            return self._generate_housing_data()
        elif dataset_key == 'titanic':
            return self._generate_titanic_data()
        elif dataset_key == 'sales':
            return self._generate_sales_data()
        elif dataset_key == 'customer_churn':
            return self._generate_churn_data()
        elif dataset_key == 'ecommerce':
            return self._generate_ecommerce_data()
        else:
            raise ValueError(f"Unknown dataset: {dataset_key}")
    
    def _generate_iris_data(self) -> pd.DataFrame:
        """Generate Iris-like dataset."""
        np.random.seed(42)
        n_samples = 150
        
        # Generate features for 3 species
        species = ['Setosa', 'Versicolor', 'Virginica']
        data = []
        
        for i, sp in enumerate(species):
            n_sp = 50
            sepal_length = np.random.normal(5.0 + i*0.8, 0.5, n_sp)
            sepal_width = np.random.normal(3.4 - i*0.2, 0.4, n_sp)
            petal_length = np.random.normal(1.5 + i*2.0, 0.6, n_sp)
            petal_width = np.random.normal(0.3 + i*0.8, 0.3, n_sp)
            
            for j in range(n_sp):
                data.append([
                    round(sepal_length[j], 1),
                    round(sepal_width[j], 1),
                    round(petal_length[j], 1),
                    round(petal_width[j], 1),
                    sp
                ])
        
        return pd.DataFrame(data, columns=[
            'Sepal_Length', 'Sepal_Width', 'Petal_Length', 'Petal_Width', 'Species'
        ])
    
    def _generate_housing_data(self) -> pd.DataFrame:
        """Generate housing price dataset."""
        np.random.seed(42)
        n_samples = 506
        
        # Generate correlated features
        crime_rate = np.random.exponential(3, n_samples)
        rooms = np.random.normal(6.3, 0.7, n_samples)
        age = np.random.uniform(2, 100, n_samples)
        distance = np.random.exponential(3.8, n_samples)
        tax = np.random.normal(408, 168, n_samples)
        
        # Price based on features (with noise)
        price = (
            50 - crime_rate * 2 +
            rooms * 8 -
            age * 0.1 -
            distance * 1.5 +
            np.random.normal(0, 5, n_samples)
        )
        price = np.maximum(price, 5)  # Minimum price
        
        return pd.DataFrame({
            'Crime_Rate': np.round(crime_rate, 2),
            'Avg_Rooms': np.round(rooms, 1),
            'Age': np.round(age, 1),
            'Distance_to_Employment': np.round(distance, 1),
            'Tax_Rate': np.round(tax, 0),
            'Median_Home_Value': np.round(price, 1)
        })
    
    def _generate_titanic_data(self) -> pd.DataFrame:
        """Generate Titanic-like dataset."""
        np.random.seed(42)
        n_samples = 891
        
        # Generate passenger data
        passenger_class = np.random.choice([1, 2, 3], n_samples, p=[0.24, 0.21, 0.55])
        sex = np.random.choice(['male', 'female'], n_samples, p=[0.65, 0.35])
        age = np.random.normal(29, 14, n_samples)
        age = np.maximum(age, 0.42)  # Minimum age
        
        # Survival based on class, sex, age
        survival_prob = (
            0.2 +  # Base survival
            (passenger_class == 1) * 0.2 +  # First class bonus
            (sex == 'female') * 0.3 +  # Female bonus
            (age < 16) * 0.1  # Child bonus
        )
        # Ensure probabilities are between 0 and 1
        survival_prob = np.clip(survival_prob, 0.0, 1.0)
        survived = np.random.binomial(1, survival_prob)
        
        # Add missing values
        age_missing = np.random.choice([True, False], n_samples, p=[0.2, 0.8])
        age[age_missing] = np.nan
        
        return pd.DataFrame({
            'Passenger_Class': passenger_class,
            'Sex': sex,
            'Age': np.round(age, 1),
            'Survived': survived
        })
    
    def _generate_sales_data(self) -> pd.DataFrame:
        """Generate time series sales data."""
        np.random.seed(42)
        
        # Generate dates
        dates = pd.date_range('2020-01-01', periods=1000, freq='D')
        
        # Generate seasonal sales pattern
        day_of_year = dates.dayofyear
        seasonal = 100 + 50 * np.sin(2 * np.pi * day_of_year / 365)
        trend = np.linspace(100, 150, 1000)
        noise = np.random.normal(0, 10, 1000)
        
        sales = seasonal + trend + noise
        sales = np.maximum(sales, 10)  # Minimum sales
        
        # Add some missing values
        missing_idx = np.random.choice(1000, 45, replace=False)
        sales[missing_idx] = np.nan
        
        return pd.DataFrame({
            'Date': dates,
            'Sales': np.round(sales, 2),
            'Product': np.random.choice(['A', 'B', 'C'], 1000),
            'Region': np.random.choice(['North', 'South', 'East', 'West'], 1000)
        })
    
    def _generate_churn_data(self) -> pd.DataFrame:
        """Generate customer churn dataset."""
        np.random.seed(42)
        n_samples = 7043
        
        # Generate customer features
        tenure = np.random.exponential(24, n_samples)
        monthly_charges = np.random.normal(65, 30, n_samples)
        total_charges = tenure * monthly_charges + np.random.normal(0, 100, n_samples)
        
        # Churn probability based on features
        churn_prob = (
            0.1 +  # Base churn
            np.maximum(0, (monthly_charges - 80) / 100) * 0.3 +  # High charges
            np.maximum(0, (12 - tenure) / 12) * 0.4  # Low tenure
        )
        churn = np.random.binomial(1, churn_prob)
        
        return pd.DataFrame({
            'Tenure_Months': np.round(tenure, 0),
            'Monthly_Charges': np.round(monthly_charges, 2),
            'Total_Charges': np.round(total_charges, 2),
            'Churn': churn
        })
    
    def _generate_ecommerce_data(self) -> pd.DataFrame:
        """Generate e-commerce transaction dataset."""
        np.random.seed(42)
        n_samples = 5000
        
        # Generate transaction data
        customer_ids = np.random.randint(1, 2000, n_samples)
        categories = np.random.choice(['Electronics', 'Clothing', 'Books', 'Home', 'Sports'], n_samples)
        amounts = np.random.lognormal(3, 1, n_samples)
        
        return pd.DataFrame({
            'Customer_ID': customer_ids,
            'Product_Category': categories,
            'Purchase_Amount': np.round(amounts, 2),
            'Session_Duration_Min': np.random.exponential(15, n_samples).round(1)
        })
    
    def create_gallery_ui(self):
        """Create rich sample dataset gallery UI."""
        st.markdown("### 🎲 Sample Dataset Gallery")
        st.markdown("Choose from our curated collection of datasets perfect for learning and experimentation!")
        
        # Filter controls
        col1, col2, col3 = st.columns(3)
        with col1:
            category_filter = st.selectbox(
                "📊 Category",
                ['All'] + list(set(d['category'] for d in self.datasets.values())),
                help="Filter by analysis type"
            )
        with col2:
            difficulty_filter = st.selectbox(
                "🎯 Difficulty",
                ['All', 'Beginner', 'Intermediate', 'Advanced'],
                help="Filter by complexity level"
            )
        with col3:
            search_term = st.text_input("🔍 Search", placeholder="Search datasets...", help="Search by name or tags")
        
        # Filter datasets
        filtered_datasets = self._filter_datasets(category_filter, difficulty_filter, search_term)
        
        if not filtered_datasets:
            st.warning("No datasets match your filters. Try adjusting the criteria.")
            return
        
        # Display datasets in grid
        cols_per_row = 2
        for i in range(0, len(filtered_datasets), cols_per_row):
            cols = st.columns(cols_per_row)
            
            for j, (key, dataset) in enumerate(filtered_datasets[i:i+cols_per_row]):
                with cols[j]:
                    self._create_dataset_card(key, dataset)
    
    def _filter_datasets(self, category_filter, difficulty_filter, search_term):
        """Filter datasets based on criteria."""
        filtered = []
        
        for key, dataset in self.datasets.items():
            # Category filter
            if category_filter != 'All' and dataset['category'] != category_filter:
                continue
            
            # Difficulty filter
            if difficulty_filter != 'All' and dataset['difficulty'] != difficulty_filter:
                continue
            
            # Search filter
            if search_term:
                search_lower = search_term.lower()
                searchable_text = (
                    dataset['name'].lower() + ' ' +
                    dataset['description'].lower() + ' ' +
                    ' '.join(dataset['tags']).lower()
                )
                if search_lower not in searchable_text:
                    continue
            
            filtered.append((key, dataset))
        
        return filtered
    
    def _create_dataset_card(self, key: str, dataset: Dict[str, Any]):
        """Create an enhanced dataset card."""
        # Card container with custom styling
        with st.container():
            # Header with thumbnail and title
            col1, col2 = st.columns([1, 4])
            with col1:
                st.markdown(f"""
                <div style="
                    font-size: 3rem; 
                    text-align: center; 
                    background: {dataset['color']}20; 
                    border-radius: 10px; 
                    padding: 10px;
                    margin-bottom: 10px;
                ">
                    {dataset['thumbnail']}
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"**{dataset['name']}**")
                st.caption(dataset['description'])
                
                # Difficulty badge
                difficulty_colors = {
                    'Beginner': '🟢',
                    'Intermediate': '🟡', 
                    'Advanced': '🔴'
                }
                st.markdown(f"{difficulty_colors[dataset['difficulty']]} {dataset['difficulty']}")
            
            # Dataset metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("📊 Rows", f"{dataset['rows']:,}")
            with col2:
                st.metric("📋 Columns", dataset['columns'])
            with col3:
                st.metric("💾 Size", f"{dataset['size_mb']:.2f} MB")
            
            # Use cases and features
            with st.expander("ℹ️ Details"):
                st.markdown("**🎯 Use Cases:**")
                for use_case in dataset['use_cases']:
                    st.markdown(f"• {use_case}")
                
                st.markdown("**📊 Key Features:**")
                st.caption(f"Target: {dataset['target']}")
                if dataset['missing_values'] > 0:
                    st.caption(f"⚠️ Missing values: {dataset['missing_values']}")
                else:
                    st.caption("✅ Clean dataset (no missing values)")
                
                st.markdown("**🎓 Learning Objectives:**")
                for objective in dataset['learning_objectives']:
                    st.markdown(f"• {objective}")
                
                # Tags
                st.markdown("**🏷️ Tags:**")
                tag_html = " ".join([f"<span style='background: {dataset['color']}30; padding: 2px 6px; border-radius: 10px; font-size: 0.8rem; margin: 2px;'>{tag}</span>" for tag in dataset['tags']])
                st.markdown(tag_html, unsafe_allow_html=True)
            
            # Load button
            if st.button(f"🚀 Load {dataset['name']}", key=f"load_{key}", use_container_width=True, type="primary"):
                with st.spinner(f"Loading {dataset['name']}..."):
                    try:
                        df = self.generate_sample_data(key)
                        
                        # Store in session state
                        st.session_state.df = df
                        st.session_state.original_df = df.copy()
                        st.session_state.file_metadata = {
                            'filename': f"{dataset['name']}.csv",
                            'format': 'sample',
                            'dataset_key': key,
                            'size_bytes': len(df) * len(df.columns) * 8,  # Rough estimate
                            'source': 'Sample Dataset Gallery'
                        }
                        
                        st.success(f"✅ Loaded {dataset['name']}! Go to the Upload tab to explore.")
                        st.balloons()
                        
                        # Quick preview
                        with st.expander("👁️ Quick Preview", expanded=True):
                            st.dataframe(df.head(), use_container_width=True)
                        
                    except Exception as e:
                        st.error(f"❌ Error loading dataset: {str(e)}")
            
            st.markdown("---")


def create_sample_dataset_gallery():
    """Create and display the sample dataset gallery."""
    gallery = SampleDatasetGallery()
    gallery.create_gallery_ui()
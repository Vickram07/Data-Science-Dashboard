# 🚀 Professional Data Science Dashboard

A comprehensive, production-ready data science platform with 65+ ML models, 50+ visualizations, and smart data quality tools.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.51+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**Author:** [Vickram](https://github.com/Vickram07) | [LinkedIn](https://linkedin.com/in/vickramv)

---

## ✨ Features

### 📊 Smart Data Quality Assessment
- **Comprehensive Quality Scoring**: 0-100 data quality score with detailed breakdown
- **Missing Values Analysis**: Heatmaps and pattern detection
- **Duplicate Detection**: Identify and handle duplicate records
- **Outlier Detection**: IQR, Z-Score, Isolation Forest, Local Outlier Factor
- **Quick Fix Actions**: Preview-before-apply with undo/redo system

### 📈 Advanced Visualizations
- **50+ Chart Types** across 8 categories
- **3D Interactive Plots** with rotation controls
- **Animated Visualizations** with play/pause
- **Hierarchical Charts**: Sunburst, Treemap, Icicle
- **Flow Diagrams**: Sankey, Network Graphs
- **Statistical Charts**: Violin, Joint, Pair plots
- **Time Series Analysis**: Decomposition, ACF/PACF plots

### 🤖 Comprehensive ML Suite
- **65+ ML Algorithms**: Regression, Classification, Clustering, Dimensionality Reduction
- **AutoML Engine**: Compare all models automatically
- **Model Explainability**: SHAP values for interpretability
- **Hyperparameter Tuning**: Grid Search, Random Search, Bayesian Optimization
- **Cross-Validation**: K-Fold, Stratified, Time Series splits

### 🔍 Interactive EDA
- **Smart Recommendations**: AI-powered chart suggestions
- **Multi-Chart Dashboards**: 2x2 and 3x3 layouts
- **Linked Brushing**: Interactive filtering across charts
- **Summary Cards**: Key metrics with trend indicators
- **Correlation Analysis**: Multiple methods with interactive heatmaps

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Vickram07/data-science-dashboard.git
cd data-science-dashboard

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Using Sample Data

1. Click **"Load Sample Dataset"** in the sidebar
2. Explore the tabs: Home, Upload, EDA, Visualize, ML Lab, Reports
3. Try different features and visualizations

## 📖 Documentation

- **[Testing Guide](TESTING_GUIDE.md)** - Comprehensive testing checklist
- **[Deployment Guide](DEPLOYMENT_GUIDE.md)** - Deploy to cloud platforms
- **[Phase 3 Summary](PHASE3_COMPLETE_SUMMARY.md)** - Complete feature list

## 🎯 Use Cases

- **Data Exploration**: Quickly understand your datasets with smart EDA tools
- **Data Quality**: Assess and improve data quality with automated fixes
- **Machine Learning**: Train and compare 65+ ML models with AutoML
- **Visualization**: Create publication-quality interactive charts
- **Model Interpretation**: Understand model predictions with SHAP
- **Education**: Learn data science concepts interactively
- **Portfolio**: Showcase data science skills with professional dashboards

## 🏗️ Project Structure

```
data-dashboard/
├── app.py                          # Main application
├── requirements.txt                # Dependencies
├── src/
│   ├── data.py                    # Data handling
│   ├── file_loaders.py            # Multi-format file support
│   ├── sample_datasets.py         # Sample dataset gallery
│   ├── data_quality.py            # Data quality assessment
│   ├── smart_quick_fixes.py       # Smart data cleaning
│   ├── viz.py                     # Basic visualizations
│   ├── viz_advanced.py            # Advanced charts
│   ├── viz_timeseries.py          # Time series charts
│   ├── viz_3d.py                  # 3D visualizations
│   ├── viz_animated.py            # Animated charts
│   ├── viz_hierarchical.py        # Hierarchical charts
│   ├── viz_flow.py                # Flow diagrams
│   ├── eda_dashboard.py           # Interactive EDA
│   ├── ml_models_registry.py      # 65+ ML models
│   ├── ml_trainer.py              # Model training
│   ├── ml_automl.py               # AutoML engine
│   └── ml_evaluation.py           # Model evaluation
├── data/
│   └── sample_data.csv            # Sample dataset
└── docs/
    ├── TESTING_GUIDE.md
    ├── DEPLOYMENT_GUIDE.md
    └── PHASE3_COMPLETE_SUMMARY.md
```

## 🛠️ Complete Tech Stack

### 🐍 Core Technologies
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.51+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

### 📊 Data Processing & Analysis
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)

### 🤖 Machine Learning Frameworks
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

### 🚀 Gradient Boosting Libraries
![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=for-the-badge&logo=xgboost&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge&logo=lightgbm&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=for-the-badge&logo=catboost&logoColor=black)

### 📈 Visualization Libraries
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge&logo=python&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-3776AB?style=for-the-badge&logo=python&logoColor=white)

### 🔍 Model Interpretation
![SHAP](https://img.shields.io/badge/SHAP-FF0080?style=for-the-badge&logo=python&logoColor=white)
![LIME](https://img.shields.io/badge/LIME-00C853?style=for-the-badge&logo=python&logoColor=white)

### 🗄️ Data Formats & Storage
![CSV](https://img.shields.io/badge/CSV-217346?style=for-the-badge&logo=microsoft-excel&logoColor=white)
![Excel](https://img.shields.io/badge/Excel-217346?style=for-the-badge&logo=microsoft-excel&logoColor=white)
![JSON](https://img.shields.io/badge/JSON-000000?style=for-the-badge&logo=json&logoColor=white)
![Parquet](https://img.shields.io/badge/Parquet-50ABF1?style=for-the-badge&logo=apache&logoColor=white)

### 🛠️ Development & Deployment
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)
![VS Code](https://img.shields.io/badge/VS_Code-007ACC?style=for-the-badge&logo=visual-studio-code&logoColor=white)

### 📦 Package Management
![pip](https://img.shields.io/badge/pip-3776AB?style=for-the-badge&logo=pypi&logoColor=white)
![Conda](https://img.shields.io/badge/Conda-44A833?style=for-the-badge&logo=anaconda&logoColor=white)

---

## 🤖 ML Models Included (65+ Algorithms)

### 📊 Regression Models (25+)
- **Linear Models:** Linear Regression, Ridge, Lasso, ElasticNet, Polynomial Regression
- **Tree-Based:** Decision Tree, Random Forest, Extra Trees, Gradient Boosting
- **Advanced Boosting:** XGBoost, LightGBM, CatBoost, AdaBoost
- **Support Vector:** SVR (Linear, RBF, Polynomial kernels)
- **Neighbors:** KNN Regressor
- **Neural Networks:** MLPRegressor
- **Ensemble:** Voting Regressor, Stacking Regressor, Bagging Regressor

### 🎯 Classification Models (17+)
- **Linear Models:** Logistic Regression, Ridge Classifier, SGD Classifier
- **Tree-Based:** Decision Tree, Random Forest, Extra Trees, Gradient Boosting
- **Advanced Boosting:** XGBoost, LightGBM, CatBoost, AdaBoost
- **Support Vector:** SVC (Linear, RBF, Polynomial kernels)
- **Neighbors:** KNN Classifier
- **Naive Bayes:** Gaussian, Multinomial, Bernoulli
- **Neural Networks:** MLPClassifier
- **Ensemble:** Voting Classifier, Stacking Classifier, Bagging Classifier

### 🔍 Clustering Algorithms (10+)
- **Partitioning:** K-Means, K-Medoids, Mini-Batch K-Means
- **Hierarchical:** Agglomerative Clustering, BIRCH
- **Density-Based:** DBSCAN, OPTICS, HDBSCAN
- **Probabilistic:** Gaussian Mixture Models (GMM)
- **Other:** Mean Shift, Spectral Clustering

### 📉 Dimensionality Reduction (8+)
- **Linear:** PCA, Incremental PCA, Kernel PCA, Sparse PCA
- **Manifold Learning:** t-SNE, UMAP, Isomap, LLE
- **Matrix Factorization:** NMF, Truncated SVD

---

## 🎨 Visualization Types (50+)

### 📊 Statistical Charts
- Histogram, Box Plot, Violin Plot, Swarm Plot
- Joint Plot, Pair Plot, Ridge Plot, Hexbin Plot
- Q-Q Plot, P-P Plot, Distribution Fit

### 📈 Relationship Charts
- Scatter Plot, Line Chart, Area Chart
- Bubble Chart, Correlation Heatmap
- Regression Plot with Confidence Intervals

### 📉 Comparison Charts
- Bar Chart, Grouped Bar, Stacked Bar
- Waterfall Chart, Funnel Chart
- Radar Chart, Parallel Coordinates

### ⏰ Time Series Charts
- Time Series Plot, Seasonal Decomposition
- ACF/PACF Plots, Rolling Statistics
- Trend Analysis with Confidence Bands

### 🎲 3D Visualizations
- 3D Scatter, 3D Surface, 3D Mesh
- 3D Line Plot, 3D Bar Chart
- Interactive Rotation Controls

### 🎬 Animated Charts
- Animated Scatter, Bar Chart Race
- Time-based Animations
- Play/Pause Controls

### 🌳 Hierarchical Charts
- Sunburst, Treemap, Icicle
- Circular Packing, Dendrogram

### 🌊 Flow & Network
- Sankey Diagram, Chord Diagram
- Network Graph, Alluvial Diagram

## 📊 Screenshots

### Smart Data Quality Assessment
![Data Quality](https://via.placeholder.com/800x400?text=Smart+Data+Quality+Assessment)

### AutoML Model Comparison
![AutoML](https://via.placeholder.com/800x400?text=AutoML+Model+Comparison)

### Interactive EDA Dashboard
![EDA Dashboard](https://via.placeholder.com/800x400?text=Interactive+EDA+Dashboard)

### Advanced Visualizations
![Visualizations](https://via.placeholder.com/800x400?text=Advanced+Visualizations)

## 🚀 Deployment

### Streamlit Community Cloud (Recommended)

1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repository
4. Deploy!

See [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) for detailed instructions.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Visualizations powered by [Plotly](https://plotly.com/)
- Machine learning with [Scikit-learn](https://scikit-learn.org/)
- Advanced ML models: [XGBoost](https://xgboost.ai/), [LightGBM](https://lightgbm.readthedocs.io/), [CatBoost](https://catboost.ai/)
- Model interpretation with [SHAP](https://shap.readthedocs.io/)

## 👨‍💻 Author

**Vickram**

[![GitHub](https://img.shields.io/badge/GitHub-Vickram07-181717?style=for-the-badge&logo=github)](https://github.com/Vickram07)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-vickramv-0A66C2?style=for-the-badge&logo=linkedin)](https://linkedin.com/in/vickramv)

---

## 🤝 Connect With Me

Feel free to reach out for:
- 💼 Collaboration opportunities
- 🐛 Bug reports or feature requests
- 💡 Project discussions
- 📚 Learning and sharing knowledge

## ⭐ Star History

If you find this project useful, please consider giving it a star!

---

**Built with ❤️ using Streamlit**

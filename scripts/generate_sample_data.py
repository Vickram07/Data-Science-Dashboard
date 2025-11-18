"""Generate sample dataset for the dashboard."""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

# Generate 1200 rows
n_rows = 1200

# Generate data
data = {
    'id': range(1, n_rows + 1),
    'name': [f"Employee_{i}" for i in range(1, n_rows + 1)],
    'age': np.random.randint(22, 65, n_rows),
    'city': np.random.choice(
        ['New York', 'San Francisco', 'Chicago', 'Boston', 'Seattle', 
         'Austin', 'Denver', 'Portland', 'Miami', 'Phoenix'],
        n_rows
    ),
    'salary': np.random.randint(45000, 150000, n_rows),
    'department': np.random.choice(
        ['Engineering', 'Marketing', 'Sales', 'HR', 'Finance'],
        n_rows
    ),
    'join_date': [
        (datetime(2015, 1, 1) + timedelta(days=int(x))).strftime('%Y-%m-%d')
        for x in np.random.randint(0, 3650, n_rows)
    ],
    'performance_score': np.round(np.random.uniform(5.0, 10.0, n_rows), 1),
    'projects_completed': np.random.randint(0, 30, n_rows),
    'satisfaction_rating': np.round(np.random.uniform(2.0, 5.0, n_rows), 1)
}

# Create DataFrame
df = pd.DataFrame(data)

# Introduce missing values (about 5%)
missing_indices = np.random.choice(df.index, size=int(n_rows * 0.05), replace=False)
missing_columns = np.random.choice(['age', 'salary', 'performance_score', 'satisfaction_rating'], 
                                   size=len(missing_indices))
for idx, col in zip(missing_indices, missing_columns):
    df.loc[idx, col] = np.nan

# Save to CSV
df.to_csv('data/sample_data.csv', index=False)
print(f"Generated sample dataset with {len(df)} rows and {len(df.columns)} columns")
print(f"Missing values: {df.isnull().sum().sum()}")

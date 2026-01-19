# 🚀 Data Science Quick Reference

## 📦 Essential Python Libraries

```python
import pandas as pd          # Data manipulation
import numpy as np           # Numerical operations
import matplotlib.pyplot as plt  # Basic plotting
import seaborn as sns        # Statistical visualization
from sklearn import ...      # Machine Learning
```

---

## 📊 Pandas Basics

```python
# Load data
df = pd.read_csv('data/file.csv')

# Explore data
df.head()              # First 5 rows
df.info()              # Data types and info
df.describe()          # Statistical summary
df.shape               # (rows, columns)
df.columns             # Column names

# Select data
df['column_name']      # Single column
df[['col1', 'col2']]   # Multiple columns
df.iloc[0:5]          # Rows by index
df.loc[df['age'] > 25] # Filter rows

# Basic operations
df.groupby('category').mean()  # Group and aggregate
df.isnull().sum()              # Count missing values
df.dropna()                    # Remove missing values
```

---

## 📈 Visualization

```python
# Matplotlib
plt.plot(x, y)
plt.scatter(x, y)
plt.hist(data, bins=20)
plt.bar(x, y)
plt.show()

# Seaborn
sns.scatterplot(data=df, x='col1', y='col2')
sns.boxplot(data=df, x='category', y='value')
sns.heatmap(df.corr(), annot=True)
sns.pairplot(df)
```

---

## 🤖 Machine Learning (scikit-learn)

### Regression
```python
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
score = r2_score(y_test, predictions)
```

### Classification
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

model = RandomForestClassifier()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
```

### Clustering
```python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=5)
clusters = kmeans.fit_predict(X)
```

### Preprocessing
```python
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# Encode categorical
le = LabelEncoder()
df['category'] = le.fit_transform(df['category'])

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
```

---

## 📝 Common Tasks

### Handle Missing Values
```python
df.fillna(0)                    # Fill with 0
df.fillna(df.mean())            # Fill with mean
df.dropna()                     # Remove rows with NaN
```

### Feature Engineering
```python
# Create new column
df['new_col'] = df['col1'] + df['col2']

# Apply function
df['category'] = df['value'].apply(lambda x: 'high' if x > 50 else 'low')
```

### Correlation
```python
df.corr()                       # Correlation matrix
df['col1'].corr(df['col2'])    # Between two columns
```

---

## 🎯 Model Evaluation Metrics

**Regression:**
- R² Score (closer to 1.0 = better)
- MSE (Mean Squared Error - lower = better)
- RMSE (Root Mean Squared Error - lower = better)

**Classification:**
- Accuracy (correct predictions / total)
- Precision (true positives / predicted positives)
- Recall (true positives / actual positives)
- F1-Score (harmonic mean of precision & recall)

---

## 💡 Pro Tips

1. **Always explore data first** - Use `.head()`, `.describe()`, `.info()`
2. **Visualize before modeling** - Graphs reveal patterns
3. **Split data properly** - Train/test split before training
4. **Start simple** - Linear models before complex ones
5. **Check for missing values** - Handle them before modeling
6. **Scale features** - Important for distance-based algorithms
7. **Evaluate models** - Don't just train, check performance!

---

## 🔗 Your Datasets Cheat Sheet

| Dataset | Type | Best For Learning |
|---------|------|-------------------|
| `students_performance.csv` | Mixed | **Start here!** Regression & Classification |
| `mall_customers.csv` | Numeric | Clustering (K-Means) |
| `HR-Employee-Attrition.csv` | Mixed | Classification |
| `train.csv` | Numeric | Regression (House Prices) |
| `sales_data.csv` | Time Series | Time series analysis |
| `movies.csv` + `ratings.csv` | Mixed | Recommendation systems |

---

**Remember:** Practice makes perfect! Code every day! 🚀


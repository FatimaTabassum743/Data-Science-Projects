# 📚 Data Science Learning Guide

## 🎯 Learning Path with Your Datasets

### **Phase 1: Data Exploration & Analysis** (Week 1-2)
**Start with:** `students_performance.csv` or `mall_customers.csv`

**What to Learn:**
- Load data with pandas (`pd.read_csv()`)
- Explore data: `.head()`, `.info()`, `.describe()`
- Basic statistics: mean, median, mode, std deviation
- Data visualization: histograms, scatter plots, box plots
- Find patterns and correlations

**Practice:**
```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data/students_performance.csv')
print(df.describe())
sns.pairplot(df[['math score', 'reading score', 'writing score']])
plt.show()
```

---

### **Phase 2: Data Preprocessing** (Week 3-4)
**Use:** `HR-Employee-Attrition.csv` (has categorical data)

**What to Learn:**
- Handle missing values
- Encode categorical variables (LabelEncoder, One-Hot Encoding)
- Feature scaling (StandardScaler, MinMaxScaler)
- Feature selection
- Train-test split

**Practice:**
```python
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Encode categorical
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

---

### **Phase 3: Supervised Learning** (Week 5-8)

#### **3a. Regression** (Week 5-6)
**Use:** `train.csv` (House Prices) or predict scores in `students_performance.csv`

**What to Learn:**
- Linear Regression
- Random Forest Regressor
- Model evaluation: R², MSE, MAE, RMSE
- Feature importance

**Practice:**
```python
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

model = RandomForestRegressor()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(f"R² Score: {r2_score(y_test, predictions)}")
```

#### **3b. Classification** (Week 7-8)
**Use:** `HR-Employee-Attrition.csv` (predict Yes/No)

**What to Learn:**
- Logistic Regression
- Random Forest Classifier
- Model evaluation: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
- ROC Curve

**Practice:**
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

model = RandomForestClassifier()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(classification_report(y_test, predictions))
```

---

### **Phase 4: Unsupervised Learning** (Week 9-10)
**Use:** `mall_customers.csv`

**What to Learn:**
- K-Means Clustering
- Elbow Method (finding optimal clusters)
- Visualization of clusters
- Customer segmentation

**Practice:**
```python
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

kmeans = KMeans(n_clusters=5)
clusters = kmeans.fit_predict(X)
plt.scatter(X[:, 0], X[:, 1], c=clusters)
plt.show()
```

---

### **Phase 5: Time Series Analysis** (Week 11-12)
**Use:** `sales_data.csv`

**What to Learn:**
- Time series visualization
- Trend analysis
- Simple forecasting (Linear Regression)
- Moving averages
- Seasonality detection

**Practice:**
```python
df['Month'] = pd.to_datetime(df['Month'])
df.set_index('Month', inplace=True)
df['Sales'].plot()
```

---

### **Phase 6: Recommendation Systems** (Week 13-14)
**Use:** `movies.csv` + `ratings.csv`

**What to Learn:**
- Content-based filtering
- Collaborative filtering basics
- Cosine similarity
- Building recommendation engine

---

## 🛠️ Essential Tools to Learn

1. **Python Libraries:**
   - `pandas` - Data manipulation
   - `numpy` - Numerical computing
   - `matplotlib` & `seaborn` - Visualization
   - `scikit-learn` - Machine Learning
   - `streamlit` - Interactive dashboards

2. **Concepts:**
   - Statistics (mean, median, correlation)
   - Machine Learning algorithms
   - Model evaluation metrics
   - Feature engineering

---

## 📖 Recommended Learning Resources

1. **Free Courses:**
   - Kaggle Learn (https://www.kaggle.com/learn)
   - Coursera: Andrew Ng's ML Course
   - YouTube: StatQuest, 3Blue1Brown

2. **Practice Platforms:**
   - Kaggle Competitions
   - Google Colab (free GPU)
   - Your own projects (like this one!)

3. **Books:**
   - "Hands-On Machine Learning" by Aurélien Géron
   - "Python for Data Analysis" by Wes McKinney

---

## ✅ Your Next Steps

1. **Start Simple:** Begin with `students_performance.csv`
   - Load it, explore it, visualize it
   - Try to predict writing score from math/reading scores

2. **Build Gradually:** Move to more complex projects
   - Each dataset teaches different skills

3. **Use Your Streamlit App:** 
   - Run `streamlit run mega_app.py`
   - See how ML models work interactively
   - Modify the code to understand it better

4. **Practice Daily:** 
   - 30-60 minutes per day
   - Work on one project at a time
   - Don't rush - understand concepts deeply

---

## 🎓 Pro Tips

- **Understand the data first** before building models
- **Visualize everything** - graphs tell stories
- **Start simple** - Linear Regression before Neural Networks
- **Practice coding** - Type code yourself, don't just copy
- **Ask questions** - Why does this work? What if I change this?
- **Build projects** - Apply what you learn

---

**Remember:** Data Science is a journey, not a destination. Keep learning and practicing! 🚀


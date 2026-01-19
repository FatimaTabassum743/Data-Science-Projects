"""
📚 Data Science Beginner Tutorial
Start here to learn data science step by step!
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 60)
print("🎓 DATA SCIENCE BEGINNER TUTORIAL")
print("=" * 60)

# ============================================
# LESSON 1: Loading and Exploring Data
# ============================================
print("\n📖 LESSON 1: Loading and Exploring Data")
print("-" * 60)

# Load the dataset
df = pd.read_csv('data/students_performance.csv')

print("\n1. First look at the data:")
print(df.head())

print("\n2. Dataset shape (rows, columns):")
print(f"   {df.shape[0]} rows, {df.shape[1]} columns")

print("\n3. Column names:")
print(df.columns.tolist())

print("\n4. Data types:")
print(df.dtypes)

print("\n5. Basic statistics:")
print(df.describe())

print("\n6. Missing values:")
print(df.isnull().sum())

# ============================================
# LESSON 2: Data Visualization
# ============================================
print("\n\n📊 LESSON 2: Data Visualization")
print("-" * 60)

# Create a simple visualization
plt.figure(figsize=(10, 6))

# Histogram of math scores
plt.subplot(2, 2, 1)
plt.hist(df['math score'], bins=20, color='skyblue', edgecolor='black')
plt.title('Distribution of Math Scores')
plt.xlabel('Math Score')
plt.ylabel('Frequency')

# Scatter plot: Math vs Reading
plt.subplot(2, 2, 2)
plt.scatter(df['math score'], df['reading score'], alpha=0.6, color='coral')
plt.title('Math Score vs Reading Score')
plt.xlabel('Math Score')
plt.ylabel('Reading Score')

# Box plot by gender
plt.subplot(2, 2, 3)
df.boxplot(column='math score', by='gender', ax=plt.gca())
plt.title('Math Scores by Gender')
plt.suptitle('')  # Remove default title

# Correlation heatmap
plt.subplot(2, 2, 4)
numeric_cols = ['math score', 'reading score', 'writing score']
correlation = df[numeric_cols].corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Score Correlations')

plt.tight_layout()
plt.savefig('data_visualization.png', dpi=150, bbox_inches='tight')
print("\n✅ Visualization saved as 'data_visualization.png'")
print("   (Check your folder to see the graphs!)")

# ============================================
# LESSON 3: Basic Analysis
# ============================================
print("\n\n🔍 LESSON 3: Basic Analysis")
print("-" * 60)

print("\n1. Average scores by gender:")
avg_by_gender = df.groupby('gender')[['math score', 'reading score', 'writing score']].mean()
print(avg_by_gender)

print("\n2. Students who passed (average >= 50):")
df['average_score'] = (df['math score'] + df['reading score'] + df['writing score']) / 3
df['passed'] = df['average_score'] >= 50
print(f"   Passed: {df['passed'].sum()} students")
print(f"   Failed: {(~df['passed']).sum()} students")

print("\n3. Pass rate by test preparation:")
pass_rate = df.groupby('test preparation course')['passed'].mean() * 100
print(pass_rate)

# ============================================
# LESSON 4: Simple Machine Learning
# ============================================
print("\n\n🤖 LESSON 4: Simple Machine Learning (Prediction)")
print("-" * 60)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Prepare data
X = df[['math score', 'reading score']]  # Features
y = df['writing score']  # Target (what we want to predict)

# Split data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

# Train a simple model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate the model
r2 = r2_score(y_test, predictions)
mse = mean_squared_error(y_test, predictions)

print(f"\n✅ Model Performance:")
print(f"   R² Score: {r2:.3f} (closer to 1.0 is better)")
print(f"   Mean Squared Error: {mse:.2f} (lower is better)")

# Example prediction
example_math = 75
example_reading = 80
predicted_writing = model.predict([[example_math, example_reading]])[0]
print(f"\n📝 Example Prediction:")
print(f"   If Math Score = {example_math} and Reading Score = {example_reading}")
print(f"   Predicted Writing Score = {predicted_writing:.1f}")

# ============================================
# LESSON 5: What You Learned
# ============================================
print("\n\n🎉 LESSON 5: What You Learned Today")
print("-" * 60)
print("""
✅ How to load and explore data with pandas
✅ How to visualize data with matplotlib and seaborn
✅ How to perform basic data analysis
✅ How to build a simple machine learning model
✅ How to evaluate model performance

📚 Next Steps:
1. Try the same analysis with other datasets (mall_customers.csv, etc.)
2. Experiment with different visualizations
3. Try different machine learning models
4. Run the Streamlit app: streamlit run mega_app.py
5. Read LEARNING_GUIDE.md for more lessons

🚀 Keep practicing! Data Science is learned by doing!
""")

print("=" * 60)
print("Tutorial Complete! 🎓")
print("=" * 60)


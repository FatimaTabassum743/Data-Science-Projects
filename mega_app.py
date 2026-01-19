import streamlit as st 
import pandas as pd 
import numpy as np 
 
# scikit-learn 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler, LabelEncoder 
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier 
from sklearn.cluster import KMeans 
from sklearn.linear_model import LinearRegression 
from sklearn.metrics.pairwise import cosine_similarity 
 
# plotting 
import matplotlib.pyplot as plt 
import seaborn as sns 
 
st.set_page_config(page_title="Mega ML Dashboard", layout="wide") 
st.title("📊 Mega Kaggle ML + Streamlit Dashboard") 
 
project = st.sidebar.selectbox( 
    "Select Project", 
    [ 
     "Student Performance", 
     "House Price Prediction", 
     "Customer Segmentation", 
     "Employee Attrition", 
     "Sales Forecasting", 
     "Movie Recommendation",
     "Heart Disease Prediction"
    ] 
) 
 
# ------------------ 1) STUDENT PERFORMANCE ------------------ 
if project == "Student Performance": 
    st.header("🎓 Student Performance (Regression + Classification)") 
 
    df = pd.read_csv("data/students_performance.csv") 
    st.write("Raw Data Preview", df.head()) 
 
    # quick feature engineering 
    df["Pass"] = ((df["math score"] + df["reading score"] + df["writing score"]) / 3) >= 50 
 
    X = df[["math score", "reading score", "writing score"]] 
    y_reg = df["writing score"] 
    y_clf = df["Pass"].astype(int) 
 
    X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.25, random_state=42) 
    _, _, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.25, random_state=42) 
 
    reg = RandomForestRegressor(n_estimators=200, random_state=42) 
    reg.fit(X_train, y_train_reg) 
 
    clf = RandomForestClassifier(n_estimators=200, random_state=42) 
    clf.fit(X_train, y_train_clf) 
 
    st.subheader("Enter Student Scores") 
    math = st.number_input("Math Score", 0,100,50) 
    reading = st.number_input("Reading Score", 0,100,50) 
    writing = st.number_input("Writing Score", 0,100,50) 
 
    prediction_marks = reg.predict([[math, reading, writing]])[0] 
    prediction_pass = clf.predict([[math, reading, writing]])[0] 
 
    st.success(f"Predicted Writing Score: {prediction_marks:.2f}") 
    st.info(f"Predicted Result: {'PASS' if prediction_pass==1 else 'FAIL'}") 
 
# ------------------ 2) HOUSE PRICE PREDICTION ------------------ 
elif project == "House Price Prediction": 
    st.header("🏠 House Price Prediction") 
 
    df = pd.read_csv("data/train.csv") 
    st.write("Dataset Shape:", df.shape) 
 
    st.write("Preview", df.head()) 
 
    # Simple feature selection (example) 
    features = ["OverallQual","GrLivArea","GarageCars","TotalBsmtSF"] 
    df = df.dropna(subset=features + ["SalePrice"]) 
    X = df[features] 
    y = df["SalePrice"] 
 
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42) 
 
    model = RandomForestRegressor(n_estimators=200) 
    model.fit(X_train, y_train) 
 
    st.subheader("Enter House Details") 
    q = st.number_input("Overall Quality (1-10)",1,10,6) 
    area = st.number_input("Ground Living Area",500,4000,1500) 
    cars = st.number_input("Garage Cars",0,5,2) 
    bsmt = st.number_input("Basement Area",0,2000,800) 
 
    pred_price = model.predict([[q, area, cars, bsmt]])[0] 
    st.success(f"Predicted Sale Price: ₹{pred_price:,.0f}") 
 
# ------------------ 3) CUSTOMER SEGMENTATION ------------------ 
elif project == "Customer Segmentation": 
    st.header("📈 Customer Segmentation (K-Means)") 
 
    df = pd.read_csv("data/mall_customers.csv") 
    st.write("Preview", df.head()) 
 
    X = df[["Annual Income (k$)","Spending Score (1-100)"]] 
    scaler = StandardScaler() 
    X_scaled = scaler.fit_transform(X) 
 
    kmeans = KMeans(n_clusters=5) 
    df["Cluster"] = kmeans.fit_predict(X_scaled) 
 
    st.write(df) 
 
    fig, ax = plt.subplots() 
    sns.scatterplot( 
        data=df, x="Annual Income (k$)", y="Spending Score (1-100)", hue="Cluster", palette="viridis", ax=ax 
    ) 
    st.pyplot(fig) 
 
# ------------------ 4) EMPLOYEE ATTRITION ------------------ 
elif project == "Employee Attrition": 
    st.header("💼 Employee Attrition Prediction") 

    df = pd.read_csv("data/HR-Employee-Attrition.csv") 
    st.write(df.head()) 

    # Create separate encoders for each column
    le_gender = LabelEncoder() 
    le_overtime = LabelEncoder() 
    
    # Fit and transform each column with its own encoder
    df["Gender"] = le_gender.fit_transform(df["Gender"]) 
    df["OverTime"] = le_overtime.fit_transform(df["OverTime"]) 

    X = df[["Age","MonthlyIncome","YearsAtCompany","Gender","OverTime"]] 
    y = df["Attrition"].apply(lambda x:1 if x=="Yes" else 0) 

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42) 
    clf = RandomForestClassifier(n_estimators=200) 
    clf.fit(X_train, y_train) 

    st.subheader("Enter Employee Info") 
    age = st.number_input("Age", 18,65,30) 
    inc = st.number_input("Monthly Income",1000,20000,5000) 
    yrs = st.number_input("Years at Company",0,40,5) 
    g = st.selectbox("Gender", ["Male","Female"]) 
    ot = st.selectbox("OverTime", ["Yes","No"]) 

    # Use the correct encoder for each feature
    feat = [[age, inc, yrs, le_gender.transform([g])[0], le_overtime.transform([ot])[0]]] 
    attr_pred = clf.predict(feat)[0] 
    st.info(f"Attrition: {'Yes' if attr_pred==1 else 'No'}")
 
# ------------------ 5) SALES FORECASTING ------------------ 
elif project == "Sales Forecasting": 
    st.header("📊 Sales Trend & Forecast") 
 
    df = pd.read_csv("data/sales_data.csv", parse_dates=["Month"]) 
    st.write(df.head()) 
 
    df["Month_Num"] = np.arange(len(df)) 
    X = df[["Month_Num"]] 
    y = df["Sales"] 
 
    model = LinearRegression() 
    model.fit(X,y) 
 
    st.line_chart(df.set_index("Month")["Sales"]) 
 
    next_month = len(df) 
    pred_sales = model.predict([[next_month]])[0] 
    st.success(f"Predicted Sales Next Month: {pred_sales:.2f}") 
 
# ------------------ 6) MOVIE RECOMMENDATION ------------------ 
elif project == "Movie Recommendation": 
    st.header("🎥 Movie Recommendation System") 
 
    movies = pd.read_csv("data/movies.csv") 
    ratings = pd.read_csv("data/ratings.csv") 
 
    st.write("Select a movie you like:") 
    selected = st.selectbox("Movies", movies["title"].unique()) 
 
    # build content matrix 
    movie_features = movies[["movieId","genres"]].copy() 
    # create genre one-hot 
    movie_features = pd.concat( 
        [movie_features, 
         movie_features["genres"].str.get_dummies("|")], axis=1 
    ).drop("genres",axis=1) 
 
    # compute similarity 
    similarity = cosine_similarity(movie_features.drop("movieId",axis=1)) 
    movie_idxs = list(movies["title"].unique()) 
    idx = movie_idxs.index(selected) 
 
    sim_scores = list(enumerate(similarity[idx])) 
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True) 
    recs = [movie_idxs[i] for i,_ in sim_scores[1:6]] 
 
    st.subheader("Recommended Movies:") 
    for r in recs: 
        st.write(r)

# ------------------ 7) HEART DISEASE PREDICTION ------------------ 
elif project == "Heart Disease Prediction": 
    st.header("❤️ Heart Disease Prediction") 

    df = pd.read_csv("data/heart_disease.csv") 
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Dataset Overview")
        st.write(f"**Total Records:** {len(df)}")
        st.write(f"**Features:** {len(df.columns) - 1}")
        st.write(f"**Target Distribution:**")
        target_counts = df['target'].value_counts()
        st.write(f"  - No Disease (0): {target_counts.get(0, 0)}")
        st.write(f"  - Disease (1): {target_counts.get(1, 0)}")
        
        st.subheader("Data Preview")
        st.dataframe(df.head(10))
    
    with col2:
        st.subheader("Feature Correlation")
        numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'target']
        corr = df[numeric_cols].corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
        st.pyplot(fig)
    
    # Prepare data for modeling
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    
    # Train model
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)
    
    # Calculate accuracy
    train_score = clf.score(X_train, y_train)
    test_score = clf.score(X_test, y_test)
    
    st.subheader("Model Performance")
    col3, col4 = st.columns(2)
    with col3:
        st.metric("Training Accuracy", f"{train_score:.2%}")
    with col4:
        st.metric("Test Accuracy", f"{test_score:.2%}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': clf.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    st.subheader("Top Feature Importance")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=feature_importance.head(10), x='Importance', y='Feature', ax=ax)
    ax.set_title('Top 10 Most Important Features')
    st.pyplot(fig)
    
    # Prediction Interface
    st.subheader("🔮 Predict Heart Disease")
    st.write("Enter patient information to predict heart disease risk:")
    
    col5, col6, col7 = st.columns(3)
    
    with col5:
        age = st.number_input("Age", 29, 77, 50)
        sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3], 
                         format_func=lambda x: {0: "Typical Angina", 1: "Atypical Angina", 
                                                2: "Non-anginal Pain", 3: "Asymptomatic"}[x])
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 94, 200, 130)
    
    with col6:
        chol = st.number_input("Serum Cholesterol (mg/dl)", 126, 564, 250)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1], 
                           format_func=lambda x: "No" if x == 0 else "Yes")
        restecg = st.selectbox("Resting ECG", [0, 1, 2],
                              format_func=lambda x: {0: "Normal", 1: "ST-T Abnormality", 
                                                     2: "Left Ventricular Hypertrophy"}[x])
        thalach = st.number_input("Max Heart Rate Achieved", 71, 202, 150)
    
    with col7:
        exang = st.selectbox("Exercise Induced Angina", [0, 1],
                            format_func=lambda x: "No" if x == 0 else "Yes")
        oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 6.2, 1.0, step=0.1)
        slope = st.selectbox("Slope of Peak Exercise ST", [0, 1, 2],
                            format_func=lambda x: {0: "Upsloping", 1: "Flat", 2: "Downsloping"}[x])
        ca = st.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3])
        thal = st.selectbox("Thalassemia", [0, 1, 2],
                           format_func=lambda x: {0: "Normal", 1: "Fixed Defect", 2: "Reversible Defect"}[x])
    
    # Make prediction
    if st.button("🔍 Predict Heart Disease", type="primary"):
        features = [[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]]
        prediction = clf.predict(features)[0]
        probability = clf.predict_proba(features)[0]
        
        st.markdown("---")
        if prediction == 1:
            st.error(f"⚠️ **Prediction: Heart Disease Detected**")
            st.write(f"**Risk Probability:** {probability[1]:.1%}")
            st.warning("⚠️ Please consult with a healthcare professional for proper diagnosis and treatment.")
        else:
            st.success(f"✅ **Prediction: No Heart Disease**")
            st.write(f"**Risk Probability:** {probability[0]:.1%}")
            st.info("💡 Maintain a healthy lifestyle with regular exercise and check-ups.")
        
        # Show probability breakdown
        col8, col9 = st.columns(2)
        with col8:
            st.metric("No Disease Probability", f"{probability[0]:.1%}")
        with col9:
            st.metric("Disease Probability", f"{probability[1]:.1%}")
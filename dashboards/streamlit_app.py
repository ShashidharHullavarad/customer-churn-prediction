"""
Streamlit Dashboard for Customer Churn Prediction
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        font-weight: bold;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Load model and preprocessing objects
@st.cache_resource
def load_model_and_preprocessors():
    try:
        model = joblib.load('models/random_forest.pkl')
        scaler = joblib.load('data/processed/scaler.pkl')
        encoders = joblib.load('data/processed/encoders.pkl')
        return model, scaler, encoders
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None

# Main app
def main():
    st.markdown('<h1 class="main-header">📊 Customer Churn Prediction Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["🏠 Home", "🔮 Predict Churn", "📈 Model Performance", "📊 Data Insights"])
    
    if page == "🏠 Home":
        show_home()
    elif page == "🔮 Predict Churn":
        show_prediction()
    elif page == "📈 Model Performance":
        show_performance()
    elif page == "📊 Data Insights":
        show_insights()

def show_home():
    st.header("Welcome to the Customer Churn Prediction System")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Customers", "5,000", "Dataset Size")
    with col2:
        st.metric("Churn Rate", "29.28%", "Overall")
    with col3:
        st.metric("Model Accuracy", "78%", "Test Set")
    
    st.markdown("---")
    
    st.subheader("📋 Project Overview")
    st.write("""
    This dashboard provides an interactive interface for predicting customer churn using machine learning.
    
    **Features:**
    - 🔮 **Predict Churn**: Enter customer details to predict churn probability
    - 📈 **Model Performance**: View detailed model metrics and visualizations
    - 📊 **Data Insights**: Explore dataset statistics and patterns
    
    **Model Details:**
    - Algorithm: Random Forest Classifier
    - Training Samples: 4,000
    - Test Samples: 1,000
    - Features: 17 customer attributes
    - Test AUC-ROC: 0.8318
    """)
    
    st.markdown("---")
    st.info("💡 **Tip**: Use the sidebar to navigate between different sections of the dashboard.")

def show_prediction():
    st.header("🔮 Predict Customer Churn")
    
    model, scaler, encoders = load_model_and_preprocessors()
    
    if model is None:
        st.error("❌ Model not found! Please train the model first by running `python src/train_model.py`")
        return
    
    st.write("Enter customer details below to predict churn probability:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Demographics")
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.slider("Age", 18, 80, 40)
        
        st.subheader("Account Information")
        tenure = st.slider("Tenure (Months)", 1, 72, 12)
        contract = st.selectbox("Contract Type", ["Month-to-Month", "One Year", "Two Year"])
        
        st.subheader("Services")
        internet = st.selectbox("Internet Service", ["DSL", "Fiber Optic", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    
    with col2:
        st.subheader("Additional Services")
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        
        st.subheader("Billing")
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
        monthly_charges = st.number_input("Monthly Charges ($)", 20.0, 150.0, 65.0)
        total_charges = st.number_input("Total Charges ($)", 20.0, 10000.0, 1000.0)
        
        st.subheader("Support & Engagement")
        support_tickets = st.number_input("Support Tickets", 0, 20, 2)
        complaints = st.number_input("Complaints", 0, 10, 0)
        login_freq = st.slider("Login Frequency (per month)", 0.0, 50.0, 15.0)
    
    if st.button("🔮 Predict Churn", type="primary"):
        # Create input dataframe
        input_data = pd.DataFrame({
            'Gender': [gender],
            'Age': [age],
            'TenureMonths': [tenure],
            'ContractType': [contract],
            'InternetService': [internet],
            'OnlineSecurity': [online_security],
            'OnlineBackup': [online_backup],
            'TechSupport': [tech_support],
            'StreamingTV': [streaming_tv],
            'StreamingMovies': [streaming_movies],
            'PaperlessBilling': [paperless],
            'PaymentMethod': [payment],
            'MonthlyCharges': [monthly_charges],
            'TotalCharges': [total_charges],
            'NumSupportTickets': [support_tickets],
            'NumComplaints': [complaints],
            'LoginFrequency': [login_freq]
        })
        
        # Preprocess
        categorical_cols = input_data.select_dtypes(include=['object']).columns
        numerical_cols = input_data.select_dtypes(include=['int64', 'float64']).columns
        
        for col in categorical_cols:
            input_data[col] = encoders[col].transform(input_data[col].astype(str))
        
        input_data[numerical_cols] = scaler.transform(input_data[numerical_cols])
        
        # Predict
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]
        
        st.markdown("---")
        st.subheader("Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if prediction == 1:
                st.error("⚠️ **High Risk of Churn**")
            else:
                st.success("✅ **Low Risk of Churn**")
        
        with col2:
            st.metric("Churn Probability", f"{probability[1]:.1%}")
        
        with col3:
            st.metric("Retention Probability", f"{probability[0]:.1%}")
        
        # Probability gauge
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.barh([0], [probability[1]], color='red' if prediction == 1 else 'green', height=0.5)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel('Churn Probability', fontsize=12)
        ax.set_title('Risk Assessment', fontsize=14, fontweight='bold')
        st.pyplot(fig)
        
        # Recommendations
        if prediction == 1:
            st.warning("""
            **Recommended Actions:**
            - 📞 Contact customer for retention offer
            - 💰 Consider discount or loyalty program
            - 🎁 Offer additional services at reduced rate
            - 📧 Send personalized retention email
            """)

def show_performance():
    st.header("📈 Model Performance Metrics")
    
    # Check if visualizations exist
    figures_path = 'reports/figures/'
    
    if not os.path.exists(figures_path):
        st.error("❌ Visualizations not found! Please train the model first.")
        return
    
    tab1, tab2, tab3 = st.tabs(["📊 Feature Importance", "🎯 Confusion Matrix", "📈 ROC Curve"])
    
    with tab1:
        st.subheader("Top Features Driving Churn")
        try:
            img = Image.open(f'{figures_path}random_forest_feature_importance.png')
            st.image(img, use_container_width=True)
            st.info("💡 Features are ranked by their importance in predicting customer churn.")
        except:
            st.warning("Feature importance plot not available.")
    
    with tab2:
        st.subheader("Model Prediction Accuracy")
        try:
            img = Image.open(f'{figures_path}random_forest_confusion_matrix.png')
            st.image(img, use_container_width=True)
            st.info("💡 The confusion matrix shows how well the model classifies churned vs. retained customers.")
        except:
            st.warning("Confusion matrix not available.")
    
    with tab3:
        st.subheader("ROC Curve - Model Discrimination")
        try:
            img = Image.open(f'{figures_path}random_forest_roc_curve.png')
            st.image(img, use_container_width=True)
            st.info("💡 AUC-ROC score of 0.83 indicates good model performance in distinguishing between classes.")
        except:
            st.warning("ROC curve not available.")

def show_insights():
    st.header("📊 Dataset Insights")
    
    try:
        df = pd.read_csv('data/raw/customer_churn.csv')
        
        st.subheader("Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", f"{len(df):,}")
        with col2:
            st.metric("Features", len(df.columns) - 1)
        with col3:
            st.metric("Churned Customers", f"{df['Churn'].sum():,}")
        with col4:
            st.metric("Churn Rate", f"{df['Churn'].mean():.1%}")
        
        st.markdown("---")
        
        # Churn distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Churn Distribution")
            fig, ax = plt.subplots(figsize=(6, 4))
            df['Churn'].value_counts().plot(kind='bar', ax=ax, color=['green', 'red'])
            ax.set_xticklabels(['Retained', 'Churned'], rotation=0)
            ax.set_ylabel('Count')
            ax.set_title('Customer Churn Distribution')
            st.pyplot(fig)
        
        with col2:
            st.subheader("Contract Type Distribution")
            fig, ax = plt.subplots(figsize=(6, 4))
            df['ContractType'].value_counts().plot(kind='bar', ax=ax, color='steelblue')
            ax.set_ylabel('Count')
            ax.set_title('Contract Types')
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        st.markdown("---")
        st.subheader("Sample Data")
        st.dataframe(df.head(10), use_container_width=True)
        
    except:
        st.error("❌ Dataset not found!")

if __name__ == "__main__":
    main()

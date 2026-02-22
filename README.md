# 📊 Customer Churn Prediction - Machine Learning Project

A comprehensive machine learning project for predicting customer churn using Random Forest and XGBoost algorithms, complete with an interactive Streamlit dashboard.

## 🎯 Project Overview

This project builds a classification model to predict customer churn for telecom/SaaS companies. It includes data preprocessing, model training, evaluation, feature importance analysis, and an interactive dashboard for predictions.

## 📂 Project Structure

```
churn-prediction/
│
├── data/
│   ├── raw/                    # Original dataset (customer_churn.csv)
│   └── processed/              # Preprocessed data and scalers
│
├── src/
│   ├── generate_dataset.py     # Generate synthetic customer data
│   ├── data_preprocessing.py   # Data cleaning and transformation
│   └── train_model.py          # Model training and evaluation
│
├── models/
│   └── random_forest.pkl       # Trained Random Forest model
│
├── dashboards/
│   └── streamlit_app.py        # Interactive Streamlit dashboard
│
├── reports/
│   └── figures/                # Visualizations (ROC curves, feature importance, etc.)
│
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Dataset (Optional - already generated)

```bash
cd src
python generate_dataset.py
```

### 3. Preprocess Data

```bash
cd src
python data_preprocessing.py
```

### 4. Train Model

```bash
cd src
python train_model.py
```

### 5. Launch Dashboard

```bash
cd dashboards
streamlit run streamlit_app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 📊 Dataset

- **Total Records**: 5,000 customers
- **Features**: 17 customer attributes
- **Target**: Churn (0 = Retained, 1 = Churned)
- **Churn Rate**: 29.28%

### Features Include:
- Demographics: Gender, Age
- Account Info: Tenure, Contract Type
- Services: Internet Service, Online Security, Tech Support, Streaming
- Billing: Payment Method, Monthly Charges, Total Charges
- Engagement: Login Frequency, Support Tickets, Complaints

## 🤖 Model Performance

### Random Forest Classifier

- **Test AUC-ROC**: 0.8318
- **Accuracy**: 78%
- **Precision (Churn)**: 69%
- **Recall (Churn)**: 44%

### Key Findings:
- **Top Churn Drivers**:
  1. Contract Type (Month-to-Month contracts have higher churn)
  2. Tenure (Newer customers more likely to churn)
  3. Monthly Charges (Higher charges correlate with churn)
  4. Tech Support (Lack of tech support increases churn)
  5. Payment Method (Electronic check users churn more)

## 📈 Visualizations

The project generates several visualizations:

1. **Feature Importance**: Shows which features most influence churn predictions
2. **Confusion Matrix**: Displays model prediction accuracy
3. **ROC Curve**: Illustrates model discrimination ability

All visualizations are saved in `reports/figures/`

## 🎨 Interactive Dashboard

The Streamlit dashboard provides:

### 🏠 Home
- Project overview and key metrics
- Model performance summary

### 🔮 Predict Churn
- Interactive form to input customer details
- Real-time churn probability prediction
- Risk assessment visualization
- Retention recommendations

### 📈 Model Performance
- Feature importance charts
- Confusion matrix
- ROC curve

### 📊 Data Insights
- Dataset statistics
- Churn distribution
- Contract type analysis
- Sample data viewer

## 💡 Usage Example

```python
import joblib
import pandas as pd

# Load model
model = joblib.load('models/random_forest.pkl')

# Prepare customer data
customer = pd.DataFrame({
    'Gender': ['Male'],
    'Age': [45],
    'TenureMonths': [12],
    # ... other features
})

# Predict
churn_probability = model.predict_proba(customer)[0][1]
print(f"Churn Probability: {churn_probability:.2%}")
```

## 🔧 Technologies Used

- **Python 3.13**
- **Machine Learning**: scikit-learn, XGBoost
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Dashboard**: Streamlit
- **Model Persistence**: joblib

## 📝 Key Insights

1. **Contract Type Matters**: Month-to-month contracts show significantly higher churn rates
2. **Early Intervention**: Customers with tenure < 6 months are at highest risk
3. **Support is Critical**: Customers without tech support are more likely to churn
4. **Payment Method**: Electronic check users have higher churn rates
5. **Engagement**: Low login frequency correlates with increased churn

## 🎯 Business Recommendations

1. **Target High-Risk Customers**: Focus retention efforts on month-to-month contract holders
2. **Improve Onboarding**: Enhance first 6 months experience to reduce early churn
3. **Promote Tech Support**: Encourage tech support adoption
4. **Payment Incentives**: Offer discounts for automatic payment methods
5. **Engagement Programs**: Implement strategies to increase customer engagement

## 📧 Contact

For questions or feedback, please open an issue in the repository.

## 📄 License

This project is for educational and demonstration purposes.

---

**Built with ❤️ for the Hackathon**

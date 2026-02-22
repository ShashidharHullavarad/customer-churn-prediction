"""
Generate synthetic customer churn dataset for telecom/SaaS company
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

def generate_churn_dataset(n_samples=5000):
    """Generate synthetic customer churn dataset"""
    
    # Customer demographics
    customer_ids = [f'CUST{str(i).zfill(6)}' for i in range(1, n_samples + 1)]
    ages = np.random.normal(40, 15, n_samples).astype(int)
    ages = np.clip(ages, 18, 80)
    
    genders = np.random.choice(['Male', 'Female'], n_samples, p=[0.52, 0.48])
    
    # Account information
    tenure_months = np.random.exponential(24, n_samples).astype(int)
    tenure_months = np.clip(tenure_months, 1, 72)
    
    contract_types = np.random.choice(
        ['Month-to-Month', 'One Year', 'Two Year'],
        n_samples,
        p=[0.55, 0.25, 0.20]
    )
    
    # Services
    internet_service = np.random.choice(
        ['DSL', 'Fiber Optic', 'No'],
        n_samples,
        p=[0.35, 0.45, 0.20]
    )
    
    online_security = np.random.choice(['Yes', 'No', 'No internet service'], n_samples)
    online_backup = np.random.choice(['Yes', 'No', 'No internet service'], n_samples)
    tech_support = np.random.choice(['Yes', 'No', 'No internet service'], n_samples)
    streaming_tv = np.random.choice(['Yes', 'No', 'No internet service'], n_samples)
    streaming_movies = np.random.choice(['Yes', 'No', 'No internet service'], n_samples)
    
    # Billing
    paperless_billing = np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4])
    payment_method = np.random.choice(
        ['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'],
        n_samples,
        p=[0.35, 0.20, 0.25, 0.20]
    )
    
    # Usage metrics
    monthly_charges = np.random.normal(65, 30, n_samples)
    monthly_charges = np.clip(monthly_charges, 20, 150)
    
    total_charges = monthly_charges * tenure_months + np.random.normal(0, 50, n_samples)
    total_charges = np.maximum(total_charges, monthly_charges)
    
    # Customer service
    num_support_tickets = np.random.poisson(2, n_samples)
    num_complaints = np.random.poisson(0.5, n_samples)
    
    # Engagement metrics
    login_frequency = np.random.exponential(15, n_samples)
    login_frequency = np.clip(login_frequency, 0, 50)
    
    # Calculate churn probability based on features
    churn_prob = np.zeros(n_samples)
    
    # Factors increasing churn
    churn_prob += (contract_types == 'Month-to-Month') * 0.3
    churn_prob += (tenure_months < 6) * 0.25
    churn_prob += (num_complaints > 2) * 0.2
    churn_prob += (payment_method == 'Electronic check') * 0.15
    churn_prob += (monthly_charges > 80) * 0.15
    churn_prob += (online_security == 'No') * 0.1
    churn_prob += (tech_support == 'No') * 0.1
    churn_prob += (login_frequency < 5) * 0.15
    
    # Factors decreasing churn
    churn_prob -= (contract_types == 'Two Year') * 0.25
    churn_prob -= (tenure_months > 24) * 0.2
    churn_prob -= (online_security == 'Yes') * 0.1
    churn_prob -= (tech_support == 'Yes') * 0.1
    
    # Normalize to [0, 1]
    churn_prob = np.clip(churn_prob, 0, 1)
    
    # Generate churn labels
    churn = (np.random.random(n_samples) < churn_prob).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'CustomerID': customer_ids,
        'Gender': genders,
        'Age': ages,
        'TenureMonths': tenure_months,
        'ContractType': contract_types,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': np.round(monthly_charges, 2),
        'TotalCharges': np.round(total_charges, 2),
        'NumSupportTickets': num_support_tickets,
        'NumComplaints': num_complaints,
        'LoginFrequency': np.round(login_frequency, 1),
        'Churn': churn
    })
    
    return df

if __name__ == '__main__':
    # Generate dataset
    print("Generating synthetic churn dataset...")
    df = generate_churn_dataset(5000)
    
    # Save to CSV
    output_path = '../data/raw/customer_churn.csv'
    df.to_csv(output_path, index=False)
    
    print(f"Dataset generated successfully!")
    print(f"Shape: {df.shape}")
    print(f"Churn rate: {df['Churn'].mean():.2%}")
    print(f"Saved to: {output_path}")
    print("\nFirst few rows:")
    print(df.head())
    print("\nDataset info:")
    print(df.info())

"""
Data preprocessing module for churn prediction
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

def load_data(filepath):
    """Load dataset from CSV"""
    return pd.read_csv(filepath)

def preprocess_data(df, is_training=True, scaler=None, encoders=None):
    """
    Preprocess the dataset
    
    Parameters:
    - df: DataFrame
    - is_training: bool, whether this is training data
    - scaler: fitted StandardScaler (for test data)
    - encoders: dict of fitted LabelEncoders (for test data)
    
    Returns:
    - X: features
    - y: target (if training)
    - scaler: fitted scaler
    - encoders: dict of fitted encoders
    """
    # Make a copy
    data = df.copy()
    
    # Drop CustomerID
    if 'CustomerID' in data.columns:
        data = data.drop('CustomerID', axis=1)
    
    # Separate features and target
    if 'Churn' in data.columns:
        X = data.drop('Churn', axis=1)
        y = data['Churn']
    else:
        X = data
        y = None
    
    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64', 'int32']).columns.tolist()
    
    # Encode categorical variables
    if is_training:
        encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
    else:
        for col in categorical_cols:
            X[col] = encoders[col].transform(X[col].astype(str))
    
    # Scale numerical features
    if is_training:
        scaler = StandardScaler()
        X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    else:
        X[numerical_cols] = scaler.transform(X[numerical_cols])
    
    return X, y, scaler, encoders

def save_preprocessed_data(X_train, X_test, y_train, y_test, scaler, encoders, output_dir='../data/processed/'):
    """Save preprocessed data and preprocessing objects"""
    # Save data
    X_train.to_csv(f'{output_dir}X_train.csv', index=False)
    X_test.to_csv(f'{output_dir}X_test.csv', index=False)
    y_train.to_csv(f'{output_dir}y_train.csv', index=False, header=True)
    y_test.to_csv(f'{output_dir}y_test.csv', index=False, header=True)
    
    # Save preprocessing objects
    joblib.dump(scaler, f'{output_dir}scaler.pkl')
    joblib.dump(encoders, f'{output_dir}encoders.pkl')
    
    print(f"Preprocessed data saved to {output_dir}")

if __name__ == '__main__':
    # Load data
    print("Loading data...")
    df = load_data('../data/raw/customer_churn.csv')
    print(f"Dataset shape: {df.shape}")
    print(f"Churn distribution:\n{df['Churn'].value_counts(normalize=True)}")
    
    # Preprocess
    print("\nPreprocessing data...")
    X, y, scaler, encoders = preprocess_data(df, is_training=True)
    
    # Split data
    print("\nSplitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Save
    save_preprocessed_data(X_train, X_test, y_train, y_test, scaler, encoders)
    
    print("\nPreprocessing complete!")
    print(f"Features: {list(X.columns)}")

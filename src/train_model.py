"""
Train Random Forest and XGBoost models for churn prediction
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_preprocessed_data():
    """Load preprocessed training and test data"""
    X_train = pd.read_csv('../data/processed/X_train.csv')
    X_test = pd.read_csv('../data/processed/X_test.csv')
    y_train = pd.read_csv('../data/processed/y_train.csv').values.ravel()
    y_test = pd.read_csv('../data/processed/y_test.csv').values.ravel()
    return X_train, X_test, y_train, y_test

def train_random_forest(X_train, y_train):
    """Train Random Forest model"""
    print("\n" + "="*50)
    print("Training Random Forest Model...")
    print("="*50)
    
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1
    )
    
    rf_model.fit(X_train, y_train)
    print("✓ Random Forest training complete!")
    
    return rf_model

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """Evaluate model performance"""
    print(f"\n{'='*50}")
    print(f"{model_name} - Performance Metrics")
    print(f"{'='*50}")
    
    # Training predictions
    y_train_pred = model.predict(X_train)
    y_train_proba = model.predict_proba(X_train)[:, 1]
    
    # Test predictions
    y_test_pred = model.predict(X_test)
    y_test_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    train_auc = roc_auc_score(y_train, y_train_proba)
    test_auc = roc_auc_score(y_test, y_test_proba)
    
    print(f"\nTraining AUC-ROC: {train_auc:.4f}")
    print(f"Test AUC-ROC: {test_auc:.4f}")
    
    print(f"\n{model_name} - Test Set Classification Report:")
    print(classification_report(y_test, y_test_pred, target_names=['No Churn', 'Churn']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_test_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    return {
        'train_auc': train_auc,
        'test_auc': test_auc,
        'y_test_pred': y_test_pred,
        'y_test_proba': y_test_proba,
        'confusion_matrix': cm
    }

def plot_feature_importance(model, feature_names, model_name):
    """Plot feature importance"""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]  # Top 15 features
    
    plt.figure(figsize=(12, 8))
    plt.title(f'{model_name} - Top 15 Feature Importances', fontsize=16, fontweight='bold')
    plt.barh(range(len(indices)), importances[indices], color='steelblue')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(f'../reports/figures/{model_name.lower().replace(" ", "_")}_feature_importance.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Feature importance plot saved!")
    plt.close()

def plot_confusion_matrix(cm, model_name):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'])
    plt.title(f'{model_name} - Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'../reports/figures/{model_name.lower().replace(" ", "_")}_confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix plot saved!")
    plt.close()

def plot_roc_curve(y_test, y_proba, model_name, auc_score):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'{model_name} - ROC Curve', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'../reports/figures/{model_name.lower().replace(" ", "_")}_roc_curve.png', dpi=300, bbox_inches='tight')
    print(f"✓ ROC curve plot saved!")
    plt.close()

if __name__ == '__main__':
    # Load data
    print("Loading preprocessed data...")
    X_train, X_test, y_train, y_test = load_preprocessed_data()
    feature_names = X_train.columns.tolist()
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Train Random Forest
    rf_model = train_random_forest(X_train, y_train)
    
    # Evaluate Random Forest
    rf_results = evaluate_model(rf_model, X_train, X_test, y_train, y_test, "Random Forest")
    
    # Save Random Forest model
    joblib.dump(rf_model, '../models/random_forest.pkl')
    print("\n✓ Random Forest model saved to ../models/random_forest.pkl")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_feature_importance(rf_model, feature_names, "Random Forest")
    plot_confusion_matrix(rf_results['confusion_matrix'], "Random Forest")
    plot_roc_curve(y_test, rf_results['y_test_proba'], "Random Forest", rf_results['test_auc'])
    
    print("\n" + "="*50)
    print("Model Training Complete!")
    print("="*50)
    print(f"\nRandom Forest Test AUC: {rf_results['test_auc']:.4f}")
    print("\nAll visualizations saved to ../reports/figures/")

"""
Utility functions for fraud detection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler


def load_creditcard_data(path):
    """Load credit card dataset"""
    df = pd.read_csv(path)
    print(f"✅ Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"   Fraud rate: {df['Class'].mean()*100:.4f}%")
    return df


def split_and_scale(X, y, test_size=0.3):
    """Split and scale data"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"✅ Train: {X_train.shape[0]} rows ({y_train.mean()*100:.4f}% fraud)")
    print(f"✅ Test: {X_test.shape[0]} rows ({y_test.mean()*100:.4f}% fraud)")
    
    return X_train, X_test, y_train, y_test, scaler


def baseline_model(X_train, y_train, X_test, y_test):
    """Train baseline model"""
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    print("\n" + "="*50)
    print("BASELINE MODEL (No Sampling)")
    print("="*50)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score: {f1_score(y_test, y_pred):.4f}")
    
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"   TN: {cm[0,0]:,} | FP: {cm[0,1]:,}")
    print(f"   FN: {cm[1,0]:,} | TP: {cm[1,1]:,}")
    
    return model, y_pred


def random_oversampling(X_train, y_train, X_test, y_test, ratio=0.5):
    """Apply Random Oversampling"""
    ros = RandomOverSampler(random_state=42, sampling_strategy=ratio)
    X_train_ros, y_train_ros = ros.fit_resample(X_train, y_train)
    
    print("\n" + "="*50)
    print("RANDOM OVERSAMPLING")
    print("="*50)
    print(f"BEFORE - Legit: {(y_train == 0).sum():,}, Fraud: {(y_train == 1).sum():,}")
    print(f"AFTER  - Legit: {(y_train_ros == 0).sum():,}, Fraud: {(y_train_ros == 1).sum():,}")
    
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_ros, y_train_ros)
    y_pred = model.predict(X_test)
    
    print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score: {f1_score(y_test, y_pred):.4f}")
    
    return model, y_pred, X_train_ros, y_train_ros


def smote_sampling(X_train, y_train, X_test, y_test, ratio=0.5):
    """Apply SMOTE"""
    smote = SMOTE(random_state=42, sampling_strategy=ratio)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    print("\n" + "="*50)
    print("SMOTE")
    print("="*50)
    print(f"BEFORE - Legit: {(y_train == 0).sum():,}, Fraud: {(y_train == 1).sum():,}")
    print(f"AFTER  - Legit: {(y_train_smote == 0).sum():,}, Fraud: {(y_train_smote == 1).sum():,}")
    
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_smote, y_train_smote)
    y_pred = model.predict(X_test)
    
    print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score: {f1_score(y_test, y_pred):.4f}")
    
    return model, y_pred, X_train_smote, y_train_smote


def undersampling(X_train, y_train, X_test, y_test, ratio=0.5):
    """Apply Undersampling"""
    rus = RandomUnderSampler(random_state=42, sampling_strategy=ratio)
    X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)
    
    print("\n" + "="*50)
    print("UNDERSAMPLING")
    print("="*50)
    print(f"BEFORE - Legit: {(y_train == 0).sum():,}, Fraud: {(y_train == 1).sum():,}")
    print(f"AFTER  - Legit: {(y_train_rus == 0).sum():,}, Fraud: {(y_train_rus == 1).sum():,}")
    
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_rus, y_train_rus)
    y_pred = model.predict(X_test)
    
    print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score: {f1_score(y_test, y_pred):.4f}")
    
    return model, y_pred, X_train_rus, y_train_rus


def plot_before_after(y_before, y_after, title):
    """Plot before vs after class distribution"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].bar(['Legitimate', 'Fraud'], 
                [(y_before == 0).sum(), (y_before == 1).sum()], 
                color=['green', 'red'])
    axes[0].set_title('BEFORE')
    axes[0].set_ylabel('Count')
    
    axes[1].bar(['Legitimate', 'Fraud'], 
                [(y_after == 0).sum(), (y_after == 1).sum()], 
                color=['green', 'red'])
    axes[1].set_title('AFTER')
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()


def plot_metrics(methods, precision_scores, recall_scores, f1_scores, title="Model Performance"):
    """Plot metrics comparison"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ['gray', 'blue', 'green', 'orange']
    
    metric_data = [
        ('Precision', precision_scores),
        ('Recall', recall_scores),
        ('F1-Score', f1_scores)
    ]
    
    for i, (name, scores) in enumerate(metric_data):
        axes[i].bar(methods, scores, color=colors)
        axes[i].set_title(name)
        axes[i].set_ylim(0, 1)
        axes[i].tick_params(axis='x', rotation=45)
        
        for j, s in enumerate(scores):
            axes[i].text(j, s + 0.02, f'{s:.3f}', ha='center')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()
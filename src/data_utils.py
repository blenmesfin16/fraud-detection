"""
Utility functions for loading and preprocessing data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

def load_fraud_data(data_path=None):
    """Load e-commerce fraud dataset."""
    if data_path is None:
        data_path = Path("data/raw/Fraud_Data.csv")
    
    df = pd.read_csv(data_path)
    print(f"Loaded Fraud_Data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Fraud rate: {df['class'].mean():.4f}")
    return df

def load_creditcard_data(data_path=None):
    """Load credit card fraud dataset."""
    if data_path is None:
        data_path = Path("data/raw/creditcard.csv")
    
    df = pd.read_csv(data_path)
    print(f"Loaded Credit Card Data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Fraud rate: {df['Class'].mean():.4f}")
    return df

def load_ip_mapping(data_path=None):
    """Load IP to country mapping dataset."""
    if data_path is None:
        data_path = Path("data/raw/IpAddress_to_Country.csv")
    
    df = pd.read_csv(data_path)
    print(f"Loaded IP Mapping: {df.shape[0]} ranges")
    return df

def ip_to_int(ip_address):
    """Convert IP address string to integer."""
    parts = ip_address.split('.')
    return int(parts[0]) * 256**3 + int(parts[1]) * 256**2 + int(parts[2]) * 256 + int(parts[3])

def get_country_from_ip(ip_int, ip_mapping_df):
    """Get country from IP integer using range lookup."""
    match = ip_mapping_df[
        (ip_mapping_df['lower_bound_ip_address'] <= ip_int) & 
        (ip_mapping_df['upper_bound_ip_address'] >= ip_int)
    ]
    if len(match) > 0:
        return match.iloc[0]['country']
    return 'Unknown'

"""Test script to verify data loading."""

import pandas as pd
from pathlib import Path

print("=" * 50)
print("Verifying Data Files")
print("=" * 50)

# Check Fraud Data
fraud_path = Path("data/raw/Fraud_Data.csv")
if fraud_path.exists():
    df_fraud = pd.read_csv(fraud_path)
    print(f"\n✓ Fraud_Data.csv loaded successfully")
    print(f"  Shape: {df_fraud.shape}")
    print(f"  Columns: {list(df_fraud.columns)}")
    print(f"  Fraud rate: {df_fraud['class'].mean():.4f}")
else:
    print("\n✗ Fraud_Data.csv not found")

# Check IP Mapping
ip_path = Path("data/raw/IpAddress_to_Country.csv")
if ip_path.exists():
    df_ip = pd.read_csv(ip_path)
    print(f"\n✓ IpAddress_to_Country.csv loaded successfully")
    print(f"  Shape: {df_ip.shape}")
    print(f"  Columns: {list(df_ip.columns)}")
else:
    print("\n✗ IpAddress_to_Country.csv not found")

# Check Credit Card Data
cc_path = Path("data/raw/creditcard.csv")
if cc_path.exists():
    df_cc = pd.read_csv(cc_path)
    print(f"\n✓ creditcard.csv loaded successfully")
    print(f"  Shape: {df_cc.shape}")
    print(f"  Columns: {list(df_cc.columns)}")
    print(f"  Fraud rate: {df_cc['Class'].mean():.4f}")
else:
    print("\n✗ creditcard.csv not found")

print("\n" + "=" * 50)

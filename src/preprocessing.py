"""
preprocessing.py
----------------
Reusable data preprocessing utilities for the Iris Classification Pipeline.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV data from the given filepath."""
    df = pd.read_csv(filepath)
    return df


def check_data_quality(df: pd.DataFrame) -> dict:
    """Return a summary of missing values and duplicate records."""
    return {
        "shape": df.shape,
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def split_features_target(df: pd.DataFrame, target_col: str):
    """Separate features (X) and target (y)."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def split_and_scale(X, y, test_size: float = 0.2, random_state: int = 42):
    """
    Perform train-test split and apply StandardScaler.
    Scaler is fit ONLY on training data to prevent data leakage.

    Returns: X_train_scaled, X_test_scaled, y_train, y_test, scaler
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit + transform on train
    X_test_scaled = scaler.transform(X_test)          # transform only on test

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

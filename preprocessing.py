import pandas as pd
from sklearn.preprocessing import LabelEncoder

def clean_data(df):
    """
    Cleans and preprocesses the input dataframe.
    - Handles missing values
    - Encodes categorical variables
    """
    # Fill missing numeric values with median
    df = df.fillna(df.median(numeric_only=True))

    # Encode categorical variables
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    return df

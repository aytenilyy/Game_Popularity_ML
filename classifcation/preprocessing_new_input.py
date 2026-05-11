import pandas as pd
import numpy as np
from textblob import TextBlob
import joblib

scaler= joblib.load("classifcation/classification_models/scaler.pkl")
selected_features = joblib.load("classifcation/classification_models/selected_features.pkl")

def get_sentiment(text):
    text = str(text)
    if text.strip() == "":
        return 0
    return TextBlob(text).sentiment.polarity

def preprocess_new_data(df):
    df = df.copy()
    df['Reviews'] = df['Reviews'].fillna('')
    df['ReleaseDate'] = pd.to_datetime(df['ReleaseDate'], errors='coerce')
    df['Release_Year'] = df['ReleaseDate'].dt.year
    df['Release_Month'] = df['ReleaseDate'].dt.month
    df['Release_Year'] = df['Release_Year'].fillna(2010)
    df['Release_Month'] = df['Release_Month'].fillna(1)

    df['Review_Length'] = df['Reviews'].apply(lambda x: len(str(x)))
    df['Review_Word_Count'] = df['Reviews'].apply(lambda x: len(str(x).split()))
    df['Review_Sentiment'] = df['Reviews'].apply(get_sentiment)
    df['Discount'] = df['PriceInitial'] - df['PriceFinal']

    df['Languages_Count'] = df['SupportedLanguages'].apply(
        lambda x: len([w for w in str(x).replace('*', '').split() if w])
        if pd.notna(x) and str(x).strip() != '' else 0
    )
    df['Has_FullAudio'] = df['SupportedLanguages'].apply(
        lambda x: int('*' in str(x))
    )

    for col in ['SteamSpyOwners', 'SteamSpyPlayersEstimate',
                'SteamSpyOwnersVariance', 'SteamSpyPlayersVariance']:
        if col in df.columns:
            df[col] = np.log1p(df[col].fillna(0))

    df.drop(columns=[
        'Reviews', 'ReleaseDate', 'QueryID', 'ResponseID',
        'SupportedLanguages', 'QueryName', 'ResponseName'
    ], inplace=True, errors='ignore')

    # Convert string TRUE/FALSE to 1/0
    for col in df.columns:
        if df[col].dtype == object:
            unique_vals = df[col].dropna().str.upper().unique()
            if all(v in ['TRUE', 'FALSE'] for v in unique_vals):
                df[col] = df[col].str.upper().map({'TRUE': 1, 'FALSE': 0})

    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype(int)

    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    df['Release_Year'] = df['Release_Year'].astype(float)
    df['Release_Month'] = df['Release_Month'].astype(float)

    X = df.select_dtypes(include=['int64', 'float64'])

    missing = [f for f in selected_features if f not in X.columns]
    if missing:
        raise ValueError(f"Missing features after preprocessing: {missing}")

    X = X[selected_features]
    X_scaled = scaler.transform(X)
    return pd.DataFrame(X_scaled, columns=X.columns)
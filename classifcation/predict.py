import pandas as pd
import numpy as np
import joblib
from textblob import TextBlob
from sklearn.metrics import accuracy_score
import sys
# ====================== LOAD SAVED FILES ======================
scaler  = joblib.load("classification_models/scaler.pkl")
selected_features = joblib.load("classification_models/selected_features.pkl")

models = {
    "Logistic Regression": joblib.load("classification_models/logistic_model.pkl"),
    "Random Forest":joblib.load("classification_models/best_random_forest.pkl"),
    "SVM":joblib.load("classification_models/best_svm.pkl"),
    "XGBoost":joblib.load("classification_models/best_xgboost.pkl"),
    "Decision Tree":joblib.load("classification_models/best_decision_tree.pkl"),
}

label_map    = {0: "Low", 1: "Medium", 2: "High"}
label_map_inv = {"Low": 0, "Medium": 1, "High": 2}

# ====================== PREPROCESSING ======================
def get_sentiment(text):
    text = str(text)
    if text.strip() == "":
        return 0
    return TextBlob(text).sentiment.polarity

def preprocess(df):
    df = df.copy()
    df['Reviews'] = df['Reviews'].fillna('')
    df['ReleaseDate'] = pd.to_datetime(df['ReleaseDate'], errors='coerce')
    df['Release_Year'] = df['ReleaseDate'].dt.year.fillna(2010)
    df['Release_Month'] = df['ReleaseDate'].dt.month.fillna(1)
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
    for col in df.columns:
        if df[col].dtype == object:
            unique_vals = df[col].dropna().astype(str).str.upper().unique()
            if all(v in ['TRUE', 'FALSE'] for v in unique_vals):
                df[col] = df[col].astype(str).str.upper().map({'TRUE': 1, 'FALSE': 0})
    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype(int)
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    df['Release_Year'] = df['Release_Year'].astype(float)
    df['Release_Month'] = df['Release_Month'].astype(float)
    X = df.select_dtypes(include=['int64', 'float64'])
    X = X[[f for f in selected_features if f in X.columns]]
    X_scaled = scaler.transform(X)
    return X_scaled


#python predict.py their_hidden_test.csv
if len(sys.argv) > 1:
    test_file = sys.argv[1]
else:
    test_file = "classification_test_data.csv"

df_test = pd.read_csv(test_file)

# ====================== PREPROCESS ======================
X_test = preprocess(df_test)

# ====================== PREDICT & EVALUATE ======================
print("=" * 60)
print("CLASSIFICATION RESULTS ON TEST SET")
print("=" * 60)

has_labels = 'GamePopularity' in df_test.columns

for model_name, model in models.items():
    preds = model.predict(X_test)
    pred_labels = [label_map[int(p)] for p in preds]

    print(f"\n{model_name}:")
    print(f"  Predictions: {pred_labels[:10]} ...")

    if has_labels:
        y_true = df_test['GamePopularity'].map(label_map_inv)
        acc = accuracy_score(y_true, preds)
        print(f"  Accuracy: {acc:.4f}")

# ====================== SAVE PREDICTIONS ======================
results = pd.DataFrame()
for model_name, model in models.items():
    preds = model.predict(X_test)
    results[model_name] = [label_map[int(p)] for p in preds]

results.to_csv("classification_predictions.csv", index=False)
print("\nPredictions saved to classification_predictions.csv")
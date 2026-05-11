import streamlit as st
import pandas as pd
import numpy as np
import joblib
from textblob import TextBlob
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Game Popularity Predictor",
    page_icon="🎮",
    layout="wide"
)

# =========================
# LOAD MODELS
# =========================
@st.cache_resource
def load_classification_models():
    return {
        "models": {
            "Logistic Regression":joblib.load("classifcation/classification_models/logistic_model.pkl"),
            "Random Forest":joblib.load("classifcation/classification_models/best_random_forest.pkl"),
            "SVM": joblib.load("classifcation/classification_models/best_svm.pkl"),
            "XGBoost":joblib.load("classifcation/classification_models/best_xgboost.pkl"),
            "Decision Tree":joblib.load("classifcation/classification_models/best_decision_tree.pkl"),
        },
        "scaler":joblib.load("classifcation/classification_models/scaler.pkl"),
        "selected_features": joblib.load("classifcation/classification_models/selected_features.pkl"),
    }

@st.cache_resource
def load_regression_models():
    return {
        "models": {
            "Random Forest":joblib.load("Regression/regression_models/random_forest_model.pkl"),
            "Linear Regression":joblib.load("Regression/regression_models/linear_regression_model.pkl"),
            "Ridge Regression":joblib.load("Regression/regression_models/ridge_model.pkl"),
            "XGBoost":joblib.load("Regression/regression_models/xgboost_model.pkl"),
        },
        "scaler":joblib.load("Regression/regression_models/scaler.pkl"),
        "selected_features": joblib.load("Regression/regression_models/selected_features.pkl"),
    }

# =========================
# PREPROCESSING FUNCTIONS
# =========================
def get_sentiment(text):
    text = str(text)
    if text.strip() == "":
        return 0
    return TextBlob(text).sentiment.polarity

def preprocess_classification(df, scaler, selected_features):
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

def preprocess_regression(df, scaler, selected_features):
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
    cols_to_drop = [
        'AboutText', 'DetailedDescrip', 'ShortDescrip',
        'SupportEmail', 'SupportURL', 'Website',
        'HeaderImage', 'LegalNotice', 'DRMNotice',
        'ExtUserAcctNotice', 'Background',
        'PCMinReqsText', 'PCRecReqsText',
        'LinuxMinReqsText', 'LinuxRecReqsText',
        'MacMinReqsText', 'MacRecReqsText'
    ]
    df.drop(columns=cols_to_drop, inplace=True, errors='ignore')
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
    if 'PriceCurrency' in df.columns:
        df['PriceCurrency'] = df['PriceCurrency'].astype('category').cat.codes
    df['Release_Year'] = df['Release_Year'].astype(float)
    df['Release_Month'] = df['Release_Month'].astype(float)
    X = df.select_dtypes(include=['int64', 'float64'])
    X = X[[f for f in selected_features if f in X.columns]]
    X_scaled = scaler.transform(X)
    return X_scaled

# =========================
# SIDEBAR
# =========================
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/8/83/Steam_icon_logo.svg", width=60)
st.sidebar.title("🎮 Game Predictor")
st.sidebar.markdown("---")

mode = st.sidebar.radio(
    "Select Task:",
    ["🏷️ Classification", "📈 Regression"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**How to use:**")
st.sidebar.markdown("1. Select task above")
st.sidebar.markdown("2. Upload your CSV file")
st.sidebar.markdown("3. View predictions")

# =========================
# MAIN PAGE
# =========================
if mode == "🏷️ Classification":
    st.title("🏷️ Game Popularity Classification")
    st.markdown("Predict whether a game is **Low**, **Medium**, or **High** popularity.")
    st.markdown("---")

    try:
        clf = load_classification_models()
    except Exception as e:
        st.error(f"Error loading classification models: {e}")
        st.stop()

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.success(f"File uploaded: {df.shape[0]} rows, {df.shape[1]} columns")

        with st.expander("Preview raw data"):
            st.dataframe(df.head())

        with st.spinner("Preprocessing..."):
            try:
                X = preprocess_classification(
                    df,
                    clf["scaler"],
                    clf["selected_features"]
                )
                st.success(f"Preprocessing done — {X.shape[0]} rows, {X.shape[1]} features")
            except Exception as e:
                st.error(f"Preprocessing failed: {e}")
                st.stop()

        label_map = {0: "Low", 1: "Medium", 2: "High"}

        with st.spinner("Running predictions..."):
            results = pd.DataFrame()
            accuracies = {}

            has_actual = 'GamePopularity' in df.columns
            label_map_inv = {"Low": 0, "Medium": 1, "High": 2}

            for model_name, model in clf["models"].items():
                preds = model.predict(X)
                results[model_name] = [label_map[int(p)] for p in preds]
                if has_actual:
                    y_true = df['GamePopularity'].map(label_map_inv)
                    accuracies[model_name] = accuracy_score(y_true, preds) * 100

            if has_actual:
                results.insert(0, "Actual", df['GamePopularity'].values)
            else:
                results.insert(0, "Actual", "N/A")

        st.markdown("### 📊 Predictions")
        st.dataframe(results, use_container_width=True)

        if has_actual and accuracies:
            st.markdown("### 🎯 Model Accuracy Comparison")
            fig, ax = plt.subplots(figsize=(8, 4))
            bars = ax.bar(accuracies.keys(), accuracies.values(), color=['#cba6f7', '#a6e3a1', '#89b4fa', '#fab387', '#f38ba8'])
            ax.set_ylabel("Accuracy (%)")
            ax.set_ylim(0, 100)
            ax.set_title("Classification Accuracy per Model")
            for bar, val in zip(bars, accuracies.values()):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                        f"{val:.1f}%", ha='center', fontsize=10)
            plt.xticks(rotation=15)
            plt.tight_layout()
            st.pyplot(fig)

        csv = results.to_csv(index=False).encode('utf-8')
        st.markdown("### 📋 Detailed Metrics")
        metrics_df = pd.DataFrame({
        "Model": list(accuracies.keys()),
        "Accuracy (%)": [f"{v:.2f}%" for v in accuracies.values()]})
        st.dataframe(metrics_df, use_container_width=True)
        st.download_button("💾 Download Results", csv, "classification_results.csv", "text/csv")

else:
    st.title("📈 Game Popularity Regression")
    st.markdown("Predict the **Recommendation Count** of a game.")
    st.markdown("---")

    try:
        reg = load_regression_models()
    except Exception as e:
        st.error(f"Error loading regression models: {e}")
        st.stop()

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.success(f"File uploaded: {df.shape[0]} rows, {df.shape[1]} columns")

        with st.expander("Preview raw data"):
            st.dataframe(df.head())

        with st.spinner("Preprocessing..."):
            try:
                X = preprocess_regression(
                    df,
                    reg["scaler"],
                    reg["selected_features"]
                )
                st.success(f"Preprocessing done — {X.shape[0]} rows, {X.shape[1]} features")
            except Exception as e:
                st.error(f"Preprocessing failed: {e}")
                st.stop()

        with st.spinner("Running predictions..."):
            results = pd.DataFrame()
            r2_scores = {}
            mse_scores = {}

            has_actual = 'RecommendationCount' in df.columns

            for model_name, model in reg["models"].items():
                preds_log = model.predict(X)
                preds_orig = np.expm1(preds_log)
                results[model_name] = preds_orig.round(0).astype(int)

                if has_actual:
                    y_true_log = np.log1p(df['RecommendationCount'])
                    r2_scores[model_name] = r2_score(y_true_log, preds_log) * 100
                    mse_scores[model_name] = mean_squared_error(y_true_log, preds_log)

            if has_actual:
                results.insert(0, "Actual", df['RecommendationCount'].values)
            else:
                results.insert(0, "Actual", "N/A")

        st.markdown("### 📊 Predictions")
        st.dataframe(results, use_container_width=True)

        if has_actual and r2_scores:
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### 🎯 R² Score Comparison")
                fig, ax = plt.subplots(figsize=(6, 4))
                bars = ax.bar(r2_scores.keys(), r2_scores.values(),
                              color=['#cba6f7', '#a6e3a1', '#89b4fa', '#fab387'])
                ax.set_ylabel("R² Score (%)")
                ax.set_ylim(0, 100)
                ax.set_title("R² per Model")
                for bar, val in zip(bars, r2_scores.values()):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                            f"{val:.1f}%", ha='center', fontsize=9)
                plt.xticks(rotation=15)
                plt.tight_layout()
                st.pyplot(fig)

            with col2:
                st.markdown("### 📉 MSE Comparison")
                fig, ax = plt.subplots(figsize=(6, 4))
                bars = ax.bar(mse_scores.keys(), mse_scores.values(),
                              color=['#cba6f7', '#a6e3a1', '#89b4fa', '#fab387'])
                ax.set_ylabel("MSE (log scale)")
                ax.set_title("MSE per Model")
                for bar, val in zip(bars, mse_scores.values()):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                            f"{val:.3f}", ha='center', fontsize=9)
                plt.xticks(rotation=15)
                plt.tight_layout()
                st.pyplot(fig)

        csv = results.to_csv(index=False).encode('utf-8')
        st.markdown("### 📋 Detailed Metrics")
        metrics_df = pd.DataFrame({
        "Model": list(r2_scores.keys()),
        "R² Score (%)": [f"{v:.2f}%" for v in r2_scores.values()],
        "MSE (log scale)": [f"{v:.4f}" for v in mse_scores.values()]})
        st.dataframe(metrics_df, use_container_width=True)
        
        st.download_button("💾 Download Results", csv, "regression_results.csv", "text/csv")
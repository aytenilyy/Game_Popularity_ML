import pandas as pd
import numpy as np
from textblob import TextBlob
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
import xgboost as xgb
import joblib

# ====================== load data ===================================
DataFrame = pd.read_csv("D:\\VScode\\GamePopularity_pred_ML_proj\\Regression\\regression_train_data.csv")

print("=" * 60)
print("DATA LOADED SUCCESSFULLY")
print(f"Dataset Shape: {DataFrame.shape}")
print("=" * 60)

# ========================= feature engineering =========================
DataFrame['Reviews'] = DataFrame['Reviews'].fillna('')

DataFrame['ReleaseDate'] = pd.to_datetime(DataFrame['ReleaseDate'], errors='coerce')
DataFrame['Release_Year'] = DataFrame['ReleaseDate'].dt.year
DataFrame['Release_Month'] = DataFrame['ReleaseDate'].dt.month

DataFrame['Review_Length'] = DataFrame['Reviews'].apply(lambda x: len(str(x)))
DataFrame['Review_Word_Count'] = DataFrame['Reviews'].apply(lambda x: len(str(x).split()))


def get_sentiment(text):
    text = str(text)
    if text.strip() == "":
        return 0
    return TextBlob(text).sentiment.polarity


DataFrame['Review_Sentiment'] = DataFrame['Reviews'].apply(get_sentiment)
DataFrame['Discount'] = DataFrame['PriceInitial'] - DataFrame['PriceFinal']

#clean lang count
DataFrame['Languages_Count'] = DataFrame['SupportedLanguages'].apply(
    lambda x: len([w for w in str(x).replace('*', '').split() if w])
    if pd.notna(x) and str(x).strip() != '' else 0
)
DataFrame['Has_FullAudio'] = DataFrame['SupportedLanguages'].apply(
    lambda x: int('*' in str(x))
)

#log transform skewed steamspy columns before feature selec. more linear so it helps all models mostly linear regression
for col in ['SteamSpyOwners', 'SteamSpyPlayersEstimate',
            'SteamSpyOwnersVariance', 'SteamSpyPlayersVariance']:
    if col in DataFrame.columns:
        DataFrame[col] = np.log1p(DataFrame[col].fillna(0))

#======================== drop irrelevant columns ===============================
DataFrame.drop(columns=[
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
DataFrame.drop(columns=cols_to_drop, inplace=True, errors='ignore')

#============================== missing values handlng ====================================
missing_percent = DataFrame.isna().mean() * 100
missing_percent = missing_percent.sort_values(ascending=False)

cols_to_drop_miss = missing_percent[missing_percent > 50].index
DataFrame.drop(columns=cols_to_drop_miss, inplace=True)

num_cols = DataFrame.select_dtypes(include=['int64', 'float64']).columns
for col in num_cols:
    DataFrame[col] = DataFrame[col].fillna(DataFrame[col].median())

cat_cols = DataFrame.select_dtypes(include=['object', 'string']).columns
for col in cat_cols:
    DataFrame[col] = DataFrame[col].fillna(DataFrame[col].mode()[0])

#================================= encoding =]]==========================================
bool_cols = DataFrame.select_dtypes(include='bool').columns
DataFrame[bool_cols] = DataFrame[bool_cols].astype(int)

if 'PriceCurrency' in DataFrame.columns:
    DataFrame['PriceCurrency'] = DataFrame['PriceCurrency'].astype('category').cat.codes

#================================= target prep ====================================
DataFrame['RecommendationCount'] = pd.to_numeric(
    DataFrame['RecommendationCount'], errors='coerce'
).fillna(0)

#log transform for target
# عشان الlinear models بتشتغل احسن مع relations linear زيها
#والrec count فالاساس هي right skewed عشان الفاليوز فيها عالية اوى لعدد قليل من الالعاب
#لو اتسابت زي ما هي المودل هيركز عالقيم العالية بس
# فا اللوج بيحل المشكلة دي وبيخليه اقرب لعلاقة خطية وقرب رينج الارقام شوية وقلل شوية الoutliers
y_raw = DataFrame['RecommendationCount']
y_log = np.log1p(y_raw)

# All numeric features (exclude target)
X_all = DataFrame.drop(columns=['RecommendationCount'])
X_all = X_all.select_dtypes(include=['int64', 'float64'])

#=========================== split data (train/test) =============================
#بنعمل split قبل الfeature selection عشان مش هينفع نختار الفيتشرز واحنا شايفين داتا التيست
# و هيحصل data leakage وممكن يأثر على الfeatures اللي هنختارها

X_train_full, X_test_full, y_train, y_test, y_train_raw, y_test_orig = train_test_split(
    X_all, y_log, y_raw, test_size=0.2, random_state=42
)

#=============================== correlation matrix & feature selection ============================
# Correlation computed ONLY on training data to avoid leakage from test set
#بنحسب correlation بين كل فيتشر والtarget

train_corr_df = X_train_full.copy()
train_corr_df['RecommendationCount_log'] = y_train.values

corr = train_corr_df.corr()
target_corr = corr['RecommendationCount_log'].drop('RecommendationCount_log')
target_corr_sorted = target_corr.abs().sort_values(ascending=False)

print("\n" + "=" * 60)
print("CORRELATION WITH LOG TARGET (RecommendationCount):")
print("=" * 60)
print(target_corr.sort_values(ascending=False))

selected_features = list(target_corr_sorted[target_corr_sorted > 0.1].index)
print("\n" + "=" * 60)
print("SELECTED FEATURES:")
print("=" * 60)
for f in selected_features:
    print(f"  - {f}")
print(f"\nTotal features selected: {len(selected_features)}")

plt.figure(figsize=(12, 8))
sns.heatmap(
    train_corr_df[selected_features + ['RecommendationCount_log']].corr(),
    cmap='coolwarm', annot=False, fmt='.2f'
)
plt.title("Correlation Matrix (selected features vs log target) - Training Data Only")
plt.tight_layout()
plt.show()

X_train = X_train_full[selected_features]
X_test = X_test_full[selected_features]

#========================== feature scaling =========================
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)


#=========================  evaluate =========================
def evaluate(name, y_true_log, y_pred_log, y_true_orig):
    r2 = r2_score(y_true_log, y_pred_log) * 100
    mse = mean_squared_error(y_true_log, y_pred_log)
    y_pred_orig = np.expm1(np.clip(y_pred_log,
                                   y_true_log.min(),
                                   y_true_log.max()))
    mape = mean_absolute_percentage_error(y_true_orig + 1, y_pred_orig + 1) * 100
    print(f"\n{'=' * 60}")
    print(f"{name.upper()} - RESULTS")
    print(f"{'=' * 60}")
    print(f"  R²   (log scale)   : {r2:.2f}%   ← primary metric")
    print(f"  MSE  (log scale)   : {mse:.4f}")
    print(f"  MAPE (orig. scale) : {mape:.1f}%")
    print(f"{'=' * 60}")
    return y_pred_orig


#================================ Model 1 - Random Forest Regressor   =================================
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_s, y_train)
y_pred_rf = rf_model.predict(X_test_s)
y_pred_orig_rf = evaluate("Random Forest Regressor",
                          y_test, y_pred_rf, y_test_orig)

#================================ Model 2 - Linear Regression  ==================================
#اللينيار ريجريشن بيشتغل أفضل لما العلاقة بين الداتا وال target تكون قريبة من line وعشان كده الlog transform كان مهم
lr_model = LinearRegression()
lr_model.fit(X_train_s, y_train)
y_pred_lr = lr_model.predict(X_test_s)
y_pred_orig_lr = evaluate("Linear Regression",
                          y_test, y_pred_lr, y_test_orig)

#================================ Model 3 - Ridge Regression =================================
#ريدج ريجريشن هو نفس فكرة اللينيار ريجريشن تقريبا لكن مع إضافة regularization
# الفكرة هنا إن الموديل مش بس يحاول يقلل الerror كمان بيمنع الcoefficients إنها تكبر اوي
# لأن ده ممكن يخلي الموديل يoverfit أو يبقى sensitive زيادة لل noise أو ال correlated features

#الalpha بيتحكم في قوة الregularization
#لو alpha صغير يبقى الموديل قريب من اللينيار ريجريشن العادي
# ولو كبير يبقى الموديل ييقلل تأثير الfeatures بشكل أكبر

#استخدمنا ridge not lasso عشان الridge مش بيوصل الcoefficients لzero عكس الlasso
#ودي هتبقى مشكلة هنا لان عندنا features مرتبطة ببعض مش هينفع نلغي منهم بطريقة lasso
alphas = [0.1, 1, 10, 50, 100]
cv_scores = [cross_val_score(Ridge(alpha=a), X_train_s, y_train,
                             cv=5, scoring='r2').mean() for a in alphas]
best_alpha = alphas[int(np.argmax(cv_scores))]

ridge_model = Ridge(alpha=best_alpha)
ridge_model.fit(X_train_s, y_train)
y_pred_ridge = ridge_model.predict(X_test_s)
y_pred_orig_ridge = evaluate(f"Ridge Regression (alpha={best_alpha})",
                             y_test, y_pred_ridge, y_test_orig)

#============================== Model 4 - XGBoost Regressor ================================

xgb_regressor = xgb.XGBRegressor(
    n_estimators=800,
    learning_rate=0.02,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    reg_alpha=0.1,
    random_state=42);

xgb_regressor.fit(
    X_train_s, y_train,

)
xgb_pred = xgb_regressor.predict(X_test_s)
y_pred_orig_xgb = evaluate("XGBoost Regressor",
                           y_test, xgb_pred, y_test_orig)

#=========================  visualization   ===========================
models_predictions = [
    ("Random Forest", y_test_orig, y_pred_orig_rf),
    ("Linear Regression", y_test_orig, y_pred_orig_lr),
    ("Ridge Regression", y_test_orig, y_pred_orig_ridge),
    ("XGBoost Regressor", y_test_orig, y_pred_orig_xgb),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for i, (model_name, y_true, y_predicted) in enumerate(models_predictions):
    axes[i].scatter(y_true, y_predicted, alpha=0.3, color='blue')
    axes[i].set_xscale('log')
    axes[i].set_yscale('log')
    axes[i].plot([y_true.min(), y_true.max()],
                 [y_true.min(), y_true.max()], 'r--')
    axes[i].set_xlabel("Actual")
    axes[i].set_ylabel("Predicted")
    axes[i].set_title(f"Actual vs Predicted - {model_name}")

for j in range(len(models_predictions), len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
plt.show()

# ====================== SAVE MODELS ======================
joblib.dump(rf_model,      "Regression/regression_models/random_forest_model.pkl")
joblib.dump(lr_model,      "Regression/regression_models/linear_regression_model.pkl")
joblib.dump(ridge_model,   "Regression/regression_models/ridge_model.pkl")
joblib.dump(xgb_regressor, "Regression/regression_models/xgboost_model.pkl")
joblib.dump(scaler,        "Regression/regression_models/scaler.pkl")
joblib.dump(selected_features, "Regression/regression_models/selected_features.pkl")

print("\nModels Saved Successfully")
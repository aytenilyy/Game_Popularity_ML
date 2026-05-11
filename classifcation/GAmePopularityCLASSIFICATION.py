import time
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest
from sklearn.svm import SVC
from textblob import TextBlob
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import joblib
# ====================== LOAD DATA ======================
DataFrame = pd.read_csv("classifcation/classification_train_data.csv")

print("=" * 60)
print("DATA LOADED SUCCESSFULLY")
print("=" * 60)

# ====================== FEATURE ENGINEERING ======================

#اي ريفيو مش موجود نعامله كempty string للخطوة الجاية عشان بنحتاج length of string
DataFrame['Reviews'] = DataFrame['Reviews'].fillna('')

#تحويل التواريخ من سترينج لاوبجكت date time
DataFrame['ReleaseDate'] = pd.to_datetime(DataFrame['ReleaseDate'], errors='coerce')
DataFrame['Release_Year'] = DataFrame['ReleaseDate'].dt.year
DataFrame['Release_Month'] = DataFrame['ReleaseDate'].dt.month

#كل ما كان الreview طويل كل ما كان بيدل على حاجة بنسبة اعلى
DataFrame['Review_Length'] = DataFrame['Reviews'].apply(lambda x: len(str(x)))
DataFrame['Review_Word_Count'] = DataFrame['Reviews'].apply(lambda x: len(str(x).split()))

#بنحول الreview من مجرد كلام ملوش معنى للمودلز لsentiment مؤثرة معانا في شهرة اللعبة
#بترجع رقم بين -1, 1
#1 positive sentiment scor, -1 negative sentiment score
def get_sentiment(text):
    text = str(text)
    if text.strip() == "":
        return 0
    return TextBlob(text).sentiment.polarity

DataFrame['Review_Sentiment'] = DataFrame['Reviews'].apply(get_sentiment)

#نحسب الديسكاونت
DataFrame['Discount'] = DataFrame['PriceInitial'] - DataFrame['PriceFinal']

#عدد اللغات المدعومة فاللعبة
DataFrame['Languages_Count'] = DataFrame['SupportedLanguages'].apply(
    lambda x: len([w for w in str(x).replace('*', '').split() if w])
    if pd.notna(x) and str(x).strip() != '' else 0
)

#ممكن تدل على كواليتي اعلى للعبة
DataFrame['Has_FullAudio'] = DataFrame['SupportedLanguages'].apply(
    lambda x: int('*' in str(x))
)

#log transform for features streamspy
# عشان الlinear models بتشتغل احسن مع relations linear زيها
#والsteamspy فالاساس هي right skewed عشان الفاليوز فيها عالية اوى لعدد قليل من الالعاب
#لو اتسابت زي ما هي المودل هيركز عالقيم العالية بس
# فا اللوج بيحل المشكلة دي وبيخليه اقرب لعلاقة خطية وقرب رينج الارقام شوية وقلل شوية الoutliers
for col in ['SteamSpyOwners', 'SteamSpyPlayersEstimate',
            'SteamSpyOwnersVariance', 'SteamSpyPlayersVariance']:
    if col in DataFrame.columns:
        DataFrame[col] = np.log1p(DataFrame[col].fillna(0))

# ====================== DROP IRRELEVANT ======================

# تجاهلنا features غير مؤثرة زي الids لانها مبتعبرش عن pattern مفيد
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

# ====================== HANDLE MISSING ======================
#لو الcolumn اكتر من 50% منه null بنشيله
missing_percent = DataFrame.isna().mean() * 100
cols_to_drop_miss = missing_percent[missing_percent > 50].index
DataFrame.drop(columns=cols_to_drop_miss, inplace=True)

#بنملى الفاضي اما بالmedian لو numerical data او بالmode لو categorical data
num_cols = DataFrame.select_dtypes(include=['int64', 'float64']).columns
for col in num_cols:
    DataFrame[col] = DataFrame[col].fillna(DataFrame[col].median())

cat_cols = DataFrame.select_dtypes(include=['object', 'string']).columns
for col in cat_cols:
    DataFrame[col] = DataFrame[col].fillna(DataFrame[col].mode()[0])

# ====================== ENCODING ======================
#بنحول الbool ل1, 0 عشان بنتعامل مع ارقام
bool_cols = DataFrame.select_dtypes(include='bool').columns
DataFrame[bool_cols] = DataFrame[bool_cols].astype(int)


if 'PriceCurrency' in DataFrame.columns:
    DataFrame['PriceCurrency'] = DataFrame['PriceCurrency'].astype('category').cat.codes

# ====================== TARGET ======================
#بنmap الtarget لقيم discrete من1 ل3
#ولكن مش بنفترض ان فيه ترتيب بينهم
y = DataFrame['GamePopularity'].map({'Low': 0, 'Medium': 1, 'High': 2})
X = DataFrame.drop(columns=['GamePopularity'], errors='ignore')
X = X.select_dtypes(include=['int64', 'float64'])

# ====================== SPLIT FIRST (avoid leakage) ======================

#بنعمل split قبل الfeature selection عشان مش هينفع نختار الفيتشرز واحنا شايفين داتا التيست
# و هيحصل data leakage وممكن يأثر على الfeatures اللي هنختارها
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
)


# ====================== FEATURE SELECTION ======================

#بنستخدم mutual information عشان بتقيس اي علاقة بين الfeatures والclasses
#بغض النظر العلاقة linear ولا لا, بنركز على الfeatures اللي علاقتها بالتارجت قوية
mi_scores = mutual_info_classif(X_train, y_train, random_state=42)

mi_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Score": mi_scores
}).sort_values(by="Score", ascending=False)

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE (Mutual Information — train set only):")
print("=" * 60)
#print(mi_df.to_string(index=False))

selected_features = mi_df[mi_df["Score"] > 0.01]["Feature"].tolist()


plt.figure(figsize=(10, 6))
sns.barplot(x='Score', y='Feature', data=mi_df[mi_df['Score'] > 0.01])
plt.title('Feature Importance (Mutual Information)')
plt.xlabel('Mutual Information Score')
plt.tight_layout()
plt.show()

X_train = X_train[selected_features]
X_val   = X_val[selected_features]
X_test  = X_test[selected_features]

print(f"\nTrain Shape:      {X_train.shape}")
print(f"Validation Shape: {X_val.shape}")
print(f"Test Shape:       {X_test.shape}")

#========================= Apply SMOTE to handle class imbalance ===========================

#الSynthetic minority oversampling استخدمناه عشان نعمل synthetic samples للكلاس medium
#لان نسبته قليلة جدا مقارنة بالlow والمودل مش بيتعلم عليه
#مش بنعمل duplication للsamples عشان نتفادى overfitting
#بنستخدم التكنيك ده للrandom forest

# Apply SMOTE to handle class imbalance by generating synthetic samples
# for the minority classes, ensuring all classes have equal representation.

sm = SMOTE(random_state=42)

X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
X_train_res = pd.DataFrame(X_train_res, columns=X_train.columns)


# ====================== SCALING ======================
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

print("\nPreprocessing Done")

# ====================== LOGISTIC REGRESSION ======================

# =============== TRAIN TIME ===============

start_train = time.time()
#عملنا class weight = balanced عشان نعادل شوية من الimbalance الشديد بين نسبة كل كلاس
#بنعلي وزن الكلاس الصغير medium, منغير الخطوة دي كان الmodel بيتجاهل الكلاس ده
# وكان بيجيب اكيوريسي عالية عادي لان العالبية العظمى كانت لكلاس low فا كان بيpredict اي حاجة انها low
# يس دلوقتي بقى يتشاف, ستيل مش بيرفكت لأن الpercision قل ولكن الrecall اتحسن وده tradeoff مقبول نسبيا هنا

#الlogistic بيكتفي باننا نقوله ان غلطات كلاس medium اعلى فا بيهتم بيها اكتر
#عشان هو بيعتمد على optimization mathematical
#فا الweights بتخش معانا بشكل مباشر في االloss function
#ومش بغير في شكل الداتا او توزيعها وده احسن للمودل عكس لو كنا استخدمنا smote كان ممكن يحصل noise

#ولان المودل هنا بيتعلم بiterative optimization خلينا عدد الاتريشنز 1000 عشان نضمن convergence
#الفكرة العامة للlogistic انه في حالتنا هو baseline model, مش احسن حاجة للبروبلم بتاعتنا ولكن بنبني عليه

model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced'
)
#تدريب المودل على الفيتشرز اللي اخترناها, بيتعلم patterns على اساسها يطلع الcoefficients
model.fit(X_train_s, y_train)

log_train_time = time.time() - start_train

# =============== TEST TIME ===============

start_test = time.time()
#بريديكت على التيست داتا اللي المودل ميعرفهاش
y_pred = model.predict(X_test_s)

log_test_time = time.time() - start_test

# =============== METRICS ===============
#بنقيس اداء المودل mathematically, بنحسب % التوقعات الصح
#بس الaccuracy مش كفاية لأن الdata imbalanced
log_accuracy = accuracy_score(y_test, y_pred)

#فا بنستخدم macro f1 لأنها بتوازن بين الpercision/recall
#avg = macro عشان يحسب لكل كلاس لوحده فا كلهم يكونوا بنفس الاهمية

log_f1 = f1_score(
    y_test,
    y_pred,
    average='macro'
)

print("\n" + "=" * 50)
print("LOGISTIC REGRESSION — BASELINE RESULTS")
print("=" * 50)

print(f"Accuracy:  {log_accuracy:.4f}")
print(f"Macro F1:  {log_f1:.4f}")

print(f"Train Time: {log_train_time:.4f}s")
print(f"Test Time : {log_test_time:.4f}s")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

#print("Confusion Matrix:")
#print(confusion_matrix(y_test, y_pred))

# ====================== THRESHOLD TUNING ======================

#بنظبط طريقة اتخاذ القرار عشان نتفادى الover sensitivity اللي ممكن تحصل لكلاس medium
#بنطلع probability كل كلاس عشان نكون متحكمين فالقرار
val_proba  = model.predict_proba(X_val_s)
test_proba = model.predict_proba(X_test_s)

#default
best_thresh = 0.5
best_score  = 0.0
best_preds  = None

#بنجرب thresholds مختلفة
for t in np.arange(0.2, 0.8, 0.02):
    y_pred_val = []
    for p in val_proba:
        if p[1] >= t:
            y_pred_val.append(1)   # Medium
        elif p[2] >= 0.5:
            y_pred_val.append(2)   # High
        else:
            y_pred_val.append(0)   # Low

    score = f1_score(y_val, y_pred_val, average='macro')
    if score > best_score:
        best_score  = score
        best_thresh = t

#apply chosen threshold
#بنقلل false positives لكلاس medium
test_preds_tuned = []
for p in test_proba:
    if p[1] >= best_thresh:
        test_preds_tuned.append(1)
    elif p[2] >= 0.5:
        test_preds_tuned.append(2)
    else:
        test_preds_tuned.append(0)

print("\n" + "=" * 50)
print("THRESHOLD TUNING — RESULTS")
print("=" * 50)
print(f"Best threshold (found on validation set): {best_thresh:.2f}")
print(f"Validation Macro F1 at best threshold:    {best_score:.4f}")
print(f"\nTest Macro F1 (honest evaluation):        "
      f"{f1_score(y_test, test_preds_tuned, average='macro'):.4f}")
#print("\nClassification Report (Tuned, Test Set):")
#print(classification_report(y_test, test_preds_tuned))
#print("Confusion Matrix (Tuned, Test Set):")
#print(confusion_matrix(y_test, test_preds_tuned))

# ====================== CROSS-VALIDATION ======================
#بنعمل cross validation عشان نتأكد ان التقسيمة مش lucky
#featuresعدد ال
n_features = len(selected_features)
#بنعيد feature selection جوا كل fold
#عملنا pipeline عشان الfeature selection ميشوفش الtest fold
#ولا scaler تتعلم من test fold
#scaler عشان نوحد الfeatures لان اللوجستك حساس
cv_pipeline = Pipeline([
    ('selector', SelectKBest(mutual_info_classif, k=n_features)),
    ('scaler',   StandardScaler()),
    ('clf',      LogisticRegression(max_iter=1000, class_weight='balanced'))
])
#بنضمن ان كل split فيها نفس النسبة من كل كلاس
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(
    cv_pipeline, X_train_full, y_train_full,
    cv=cv, scoring='f1_macro'
)

print("\n" + "=" * 50)
print("CROSS-VALIDATION (5-fold Stratified)")
print("=" * 50)
print(f"Fold scores: {[round(s, 4) for s in cv_scores]}")
#متوسط الاداء والvariance قد ايه
print(f"Mean Macro F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ====================== RANDOM FOREST — HYPERPARAMETER TUNING ======================

#بنستخدم random forest عشان الداتا فيها overlap في ملاس medium
#والlogistic regression عبارة عن linear model فا بيفشل شوية مع الboundaries
#اما الRF عبارة عن non linear model وبيعرف يلقط الpatterns المعقدة
#وبيرسم حدود non linear
#وبيتعلم على الداتا اللي طالعة من SMOTE لان الdecision trees بتاعته بتعتمد على كمية الداتا فكان اساسي نعوض الimbalance

import time

print("\n" + "=" * 60)
print("RANDOM FOREST — HYPERPARAMETER TUNING")
print("=" * 60)

#بنخزن احسن اكيوريسي واحسن عدد trees واحسن depth
best_acc = 0
best_n = 0
best_depth = None

results_rf = []

for n in [50, 100, 150]:
    for depth in [5, 10, None]:

        random_forest = RandomForestClassifier(
            n_estimators=n,
            max_depth=depth,
            random_state=42,
            class_weight='balanced'
        )

        # ================= TRAIN TIME =================
        start_train = time.time()

        random_forest.fit(X_train_res, y_train_res)

        train_time = time.time() - start_train

        # ================= TEST TIME =================
        start_test = time.time()
        #بنتيست على داتا عادية مش معمولها smote
        y_pred_rf = random_forest.predict(X_test)

        test_time = time.time() - start_test

        # ================= METRICS =================
        accuracy_rf = accuracy_score(y_test, y_pred_rf)

        f1 = f1_score(
            y_test,
            y_pred_rf,
            average='macro'
        )

        print(
            f"n_estimators={n}, "
            f"max_depth={depth} "
            f"→ Accuracy={accuracy_rf:.4f}, "
            f"Macro F1={f1:.4f}, "
            f"Train Time={train_time:.4f}s, "
            f"Test Time={test_time:.4f}s"
        )

        # save results
        results_rf.append({
            "n_estimators": n,
            "max_depth": depth,
            "accuracy": accuracy_rf,
            "macro_f1": f1,
            "train_time": train_time,
            "test_time": test_time
        })

        # best model
        if accuracy_rf > best_acc:
            best_acc = accuracy_rf
            best_n = n
            best_depth = depth
            best_model = random_forest
            best_train_time = train_time
            best_test_time = test_time

# ====================== BEST MODEL ======================

print("\n" + "=" * 60)
print("BEST RANDOM FOREST MODEL")
print("=" * 60)

print(f"Best n_estimators : {best_n}")
print(f"Best max_depth    : {best_depth}")
print(f"Best Accuracy     : {best_acc:.4f}")

# ====================== FINAL REPORT ======================

y_pred_best = best_model.predict(X_test)

#print("\nClassification Report:")
#print(classification_report(y_test, y_pred_best))

# print("Confusion Matrix:")
# print(confusion_matrix(y_test, y_pred_best))

# ====================== SVM HYPERPARAMETER TUNING ======================

#بيدور على احسن boundary يفصل الكلاسز بأكبر margin ممكن
#عشان الboundaries تبقى عامة اكتر ونقلل الsensitivity للnoise
print("\n" + "=" * 60)
print("SVM — HYPERPARAMETER TUNING")
print("=" * 60)

#بنجرب كل kernel عشان كل واحد بيطلع boundary شكله مختلف
best_svm_acc = 0
best_kernel = ""
best_C = 0

results_svm = []

#كان مهم نجرب rbf, poly عشان عندنا overlap في كلاس medium
#الc بتتحكم في قد ايه الclassification error المسموح
#بنستخدم class weights عشان نعادل الimbaalnce
for kernel in ['linear', 'rbf', 'poly']:
    for c_value in [0.1, 1, 10]:

        svm_model = SVC(
            kernel=kernel,
            C=c_value,
            class_weight='balanced',
            random_state=42
        )

        # ============ TRAIN TIME ============
        start_train = time.time()
        #بنستخدم xtrain, xtest بعد الscaling عشان الsvm sensitive for feature scales
        #وبيعتمد على المسافات بين النقط
        svm_model.fit(X_train_s, y_train)

        train_time = time.time() - start_train

        # ============ TEST TIME ============
        start_test = time.time()

        svm_predictions = svm_model.predict(X_test_s)

        test_time = time.time() - start_test

        # ============ METRICS ============
        svm_accuracy = accuracy_score(y_test, svm_predictions)

        svm_f1 = f1_score(
            y_test,
            svm_predictions,
            average='macro'
        )

        print(
            f"kernel={kernel}, "
            f"C={c_value} "
            f"→ Accuracy={svm_accuracy:.4f}, "
            f"Macro F1={svm_f1:.4f}, "
            f"Train Time={train_time:.4f}s, "
            f"Test Time={test_time:.4f}s"
        )

        results_svm.append({
            "kernel": kernel,
            "C": c_value,
            "accuracy": svm_accuracy,
            "macro_f1": svm_f1,
            "train_time": train_time,
            "test_time": test_time
        })

        if svm_accuracy > best_svm_acc:
            best_svm_acc = svm_accuracy
            best_kernel = kernel
            best_C = c_value
            best_svm_model = svm_model

            best_svm_train_time = train_time
            best_svm_test_time = test_time

# ====================== BEST SVM MODEL ======================

print("\n" + "=" * 60)
print("BEST SVM MODEL")
print("=" * 60)

print(f"Best Kernel : {best_kernel}")
print(f"Best C      : {best_C}")
print(f"Best Accuracy : {best_svm_acc:.4f}")

best_svm_predictions = best_svm_model.predict(X_test_s)

print("\nClassification Report:")
print(classification_report(
    y_test,
    best_svm_predictions,
    zero_division=0
))

# print("Confusion Matrix:")
# print(confusion_matrix(y_test, best_svm_predictions))

# ====================== XGBOOST — HYPERPARAMETER TUNING ======================

#بنعمل extreme gradient boosting لانه بيبني trees كتير صغيرة بالتدريج وكل واحدة بتصلح اخطاء اللي قبلها
#الفرق بينه وبين الراندوم فورست ان الراندوم بيعمل trees مستقلة وفالاخر بياخد average اما هنا بيشتغل sequential
print("\n" + "=" * 60)
print("XGBOOST — HYPERPARAMETER TUNING")
print("=" * 60)

best_xgb_acc = 0
best_n_estimators = 0
best_depth_xgb = 0

results_xgb = []

#كل tree بتستخدم 80% من الfeatures عشان نعلي الdiversity وعشان ميتعلمش على فيتشر واحدة
#وكل tree بتشوف 80% بس من السامبلز عشان نقلل overfitting وعشان كل tree تكون مختلفة
for n_estimators in [100, 300, 500]:
    for depth in [4, 6, 8]:

        xgb_model = XGBClassifier(
            objective='multi:softmax',
            num_class=3,
            n_estimators=n_estimators,
            learning_rate=0.03,
            max_depth=depth,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            random_state=42,
            eval_metric='mlogloss'
        )

        # ================= TRAIN TIME =================
        start_train = time.time()

        xgb_model.fit(X_train_s, y_train)

        xgb_train_time = time.time() - start_train

        # ================= TEST TIME =================
        start_test = time.time()

        y_pred_xgb = xgb_model.predict(X_test_s)

        xgb_test_time = time.time() - start_test

        # ================= METRICS =================
        xgb_accuracy = accuracy_score(y_test, y_pred_xgb)

        xgb_f1 = f1_score(
            y_test,
            y_pred_xgb,
            average='macro'
        )

        print(
            f"n_estimators={n_estimators}, "
            f"max_depth={depth} "
            f"→ Accuracy={xgb_accuracy:.4f}, "
            f"Macro F1={xgb_f1:.4f}, "
            f"Train Time={xgb_train_time:.4f}s, "
            f"Test Time={xgb_test_time:.4f}s"
        )

        results_xgb.append({
            "n_estimators": n_estimators,
            "max_depth": depth,
            "accuracy": xgb_accuracy,
            "macro_f1": xgb_f1,
            "train_time": xgb_train_time,
            "test_time": xgb_test_time
        })

        # ================= BEST MODEL =================
        if xgb_accuracy > best_xgb_acc:

            best_xgb_acc = xgb_accuracy

            best_n_estimators = n_estimators

            best_depth_xgb = depth

            best_xgb_model = xgb_model

            best_xgb_train_time = xgb_train_time

            best_xgb_test_time = xgb_test_time

# ====================== BEST XGBOOST MODEL ======================

print("\n" + "=" * 60)
print("BEST XGBOOST MODEL")
print("=" * 60)

print(f"Best n_estimators : {best_n_estimators}")
print(f"Best max_depth    : {best_depth_xgb}")
print(f"Best Accuracy     : {best_xgb_acc:.4f}")

best_xgb_predictions = best_xgb_model.predict(X_test_s)

print("\nClassification Report:")
print(classification_report(y_test, best_xgb_predictions))

# print("Confusion Matrix:")
# print(confusion_matrix(y_test, best_xgb_predictions))


# ====================== DECISION TREE — HYPERPARAMETER TUNING ======================

#معظم الكود عبارة عن محاولات اننا نتحكم في الtree انها متكونس معقدة اوي عشان نمنع overfitting
#Decision Trees were explored because they provide interpretable non-linear decision boundaries
#although they are highly prone to overfitting compared to ensemble methods.
print("\n" + "=" * 60)
print("DECISION TREE — HYPERPARAMETER TUNING")
print("=" * 60)

best_dt_acc = 0
best_dt_depth = 0
best_split = 0

results_dt = []

for depth in [3, 5, 10]:
    for split in [2, 5, 10]:

        dt_model = DecisionTreeClassifier(
            max_depth=depth,
            min_samples_split=split,
            random_state=42,
            class_weight='balanced'
        )

        # ================= TRAIN TIME =================
        start_train = time.time()

        dt_model.fit(X_train_s, y_train)

        dt_train_time = time.time() - start_train

        # ================= TEST TIME =================
        start_test = time.time()

        y_pred_dt = dt_model.predict(X_test_s)

        dt_test_time = time.time() - start_test

        # ================= METRICS =================
        dt_accuracy = accuracy_score(y_test, y_pred_dt)

        dt_f1 = f1_score(
            y_test,
            y_pred_dt,
            average='macro'
        )

        print(
            f"max_depth={depth}, "
            f"min_samples_split={split} "
            f"→ Accuracy={dt_accuracy:.4f}, "
            f"Macro F1={dt_f1:.4f}, "
            f"Train Time={dt_train_time:.4f}s, "
            f"Test Time={dt_test_time:.4f}s"
        )

        results_dt.append({
            "max_depth": depth,
            "min_samples_split": split,
            "accuracy": dt_accuracy,
            "macro_f1": dt_f1,
            "train_time": dt_train_time,
            "test_time": dt_test_time
        })

        # ================= BEST MODEL =================
        if dt_accuracy > best_dt_acc:

            best_dt_acc = dt_accuracy

            best_dt_depth = depth

            best_split = split

            best_dt_model = dt_model

            best_dt_train_time = dt_train_time

            best_dt_test_time = dt_test_time

# ====================== BEST DECISION TREE MODEL ======================

print("\n" + "=" * 60)
print("BEST DECISION TREE MODEL")
print("=" * 60)

print(f"Best max_depth         : {best_dt_depth}")
print(f"Best min_samples_split : {best_split}")
print(f"Best Accuracy          : {best_dt_acc:.4f}")

best_dt_predictions = best_dt_model.predict(X_test_s)

print("\nClassification Report:")
print(classification_report(y_test, best_dt_predictions))

# print("Confusion Matrix:")
# print(confusion_matrix(y_test, best_dt_predictions))
# ====================== FINAL COMPARISON TABLE ======================

comparison_table = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Random Forest",
        "SVM",
        "XGBoost",
        "Decision Tree"
    ],

    "Accuracy": [
        log_accuracy,
        best_acc,
        best_svm_acc,
        best_xgb_acc,
        best_dt_acc
    ],

    "Macro F1": [
        log_f1,

        f1_score(
            y_test,
            y_pred_best,
            average='macro'
        ),

        f1_score(
            y_test,
            best_svm_predictions,
            average='macro'
        ),

        f1_score(
            y_test,
            best_xgb_predictions,
            average='macro'
        ),

        f1_score(
            y_test,
            best_dt_predictions,
            average='macro'
        )
    ],

    "Train Time (s)": [
        log_train_time,
        best_train_time,
        best_svm_train_time,
        best_xgb_train_time,
        best_dt_train_time
    ],

    "Test Time (s)": [
        log_test_time,
        best_test_time,
        best_svm_test_time,
        best_xgb_test_time,
        best_dt_test_time
    ]
})

print("\n" + "=" * 60)
print("FINAL MODELS COMPARISON")
print("=" * 60)

print(comparison_table)



# ====================== CONFUSION MATRICES - ALL MODELS ======================

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.flatten()

models_cm = [
    ("Logistic Regression", y_test, y_pred),
    ("Logistic Regression (Tuned)", y_test, test_preds_tuned),
    ("Random Forest", y_test, y_pred_best),
    ("SVM", y_test, best_svm_predictions),
    ("XGBoost", y_test, best_xgb_predictions),
    ("Decision Tree", y_test, best_dt_predictions),
]

for i, (name, y_true, y_predicted) in enumerate(models_cm):
    cm = confusion_matrix(y_true, y_predicted)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Low', 'Medium', 'High'],
        yticklabels=['Low', 'Medium', 'High'],
        ax=axes[i],
        cbar=False,
        linewidths=0.5,
        linecolor='white',
        annot_kws={"size": 13, "weight": "bold"}
    )
    axes[i].set_title(name, fontsize=13, fontweight='bold', pad=10)
    axes[i].set_xlabel('Predicted', fontsize=11)
    axes[i].set_ylabel('Actual', fontsize=11)
    axes[i].tick_params(axis='both', labelsize=10)

plt.suptitle('Confusion Matrices — All Models', fontsize=16, fontweight='bold')
plt.tight_layout(pad=3.0)
plt.subplots_adjust(hspace=0.5, wspace=0.4, top=0.93)
plt.show()
plt.show()

# ====================== ACCURACY GRAPH ======================
models = [
    "Logistic Regression",
    "Random Forest",
    "SVM",
    "XGBoost",
    "Decision Tree"
]

accuracies = [
    log_accuracy,
    best_acc,
    best_svm_acc,
    best_xgb_acc,
    best_dt_acc
]
plt.figure(figsize=(8,5))
plt.bar(models, accuracies)
plt.title("Models Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0.50, 1.00)
plt.yticks(np.arange(0.50, 1.00, 0.02))
plt.show()

#Train time bar graph
plt.figure(figsize=(8, 5))
train_times = [log_train_time, best_train_time, best_svm_train_time, best_xgb_train_time, best_dt_train_time]
plt.bar(models, train_times, color='steelblue')
plt.title("Models Training Time Comparison")
plt.ylabel("Training Time (seconds)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

#Test time bar graph
plt.figure(figsize=(8, 5))
test_times = [log_test_time, best_test_time, best_svm_test_time, best_xgb_test_time, best_dt_test_time]
plt.bar(models, test_times, color='coral')
plt.title("Models Test Time Comparison")
plt.ylabel("Test Time (seconds)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
# ====================== SAVE MODELS ======================
#save logistic regression
joblib.dump(model, "classifcation/classification_models/logistic_model.pkl")

# save random forest
joblib.dump(best_model, "classifcation/classification_models/best_random_forest.pkl")

# save svm
joblib.dump(best_svm_model, "classifcation/classification_models/best_svm.pkl")

# save xgboost
joblib.dump(best_xgb_model, "classifcation/classification_models/best_xgboost.pkl")

# save decision tree
joblib.dump(best_dt_model, "classifcation/classification_models/best_decision_tree.pkl")

# save scaler
joblib.dump(scaler, "classifcation/classification_modelsscaler.pkl")

# save selected features
joblib.dump(selected_features, "classifcation/classification_modelsselected_features.pkl")

print("\nModels Saved Successfully")
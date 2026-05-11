
import tkinter as tk
from tkinter import ttk, messagebox
import threading, traceback
import numpy as np
import pandas as pd
from textblob import TextBlob
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
import xgboost as xgb

CSV_PATH = "D:\\VScode\\GamePopularity_pred_ML_proj\\Regression\\regression_train_data.csv"
POPULAR_THRESHOLD = 500  #overridden at runtime

#بناخد data from user ونحولها لنفس شكل train data
#اول حاجة لما الinterface يفتح هي ان المودلز كلها تتدرب على الtrain data عشان نطلع الpatterns
#بعدين بيبعت الداتا للmodels ويفهمهالهم, بناخد الفيتشرز اللي منطقي تكوت مع اليوزر العادي
#بنتعامل pre release فا مش بنستخدم داتا زي steamspy
#والفيتشرز الناقصة بيتعملها fill بالمتوسط بتاع ال train data

#median ratios from training data
SPY_RATIOS = {
    "SteamSpyPlayersEstimate": 0.9452,
    "SteamSpyOwnersVariance":  0.8330,
    "SteamSpyPlayersVariance": 0.7881,
}

FEATURE_MEDIANS = {
    "RequiredAge":                  0.0,
    "DeveloperCount":               1.0,
    "DLCCount":                     0.0,
    "Metacritic":                   0.0,
    "MovieCount":                   1.0,
    "PackageCount":                 1.0,
    "PublisherCount":               1.0,
    "ScreenshotCount":              8.0,
    "SteamSpyOwners":               9.14,
    "SteamSpyOwnersVariance":       7.84,
    "SteamSpyPlayersEstimate":      8.28,
    "SteamSpyPlayersVariance":      7.43,
    "AchievementCount":             0.0,
    "AchievementHighlightedCount":  0.0,
    "IsFree":                       0.0,
    "PurchaseAvail":                1.0,
    "PlatformLinux":                0.0,
    "PlatformMac":                  0.0,
    "PCReqsHaveMin":                1.0,
    "PCReqsHaveRec":                0.0,
    "MacReqsHaveMin":               0.0,
    "CategoryMultiplayer":          0.0,
    "CategoryCoop":                 0.0,
    "CategoryMMO":                  0.0,
    "GenreIsAction":                0.0,
    "GenreIsCasual":                0.0,
    "GenreIsRPG":                   0.0,
    "GenreIsFreeToPlay":            0.0,
    "GenreIsMassivelyMultiplayer":  0.0,
    "PriceInitial":                 5.99,
    "PriceFinal":                   5.99,
    "Discount":                     0.0,
    "Release_Year":                 2015.0,
    "Release_Month":                6.0,
    "Review_Length":                0.0,
    "Review_Word_Count":            0.0,
    "Review_Sentiment":             0.0,
    "Has_FullAudio":                0.0,
    "Languages_Count":              5.0,
}

SAMPLE_REVIEWS = [
    "(none)",
    "Absolutely amazing game, best I've played all year!",
    "Decent game, nothing special but enjoyable.",
    "Terrible experience, full of bugs and crashes.",
    "Great story but the gameplay gets repetitive fast.",
    "Hidden gem! Underrated with beautiful graphics.",
    "Not worth the price. Very disappointing.",
    "Addictive multiplayer, my friends and I love it.",
    "Average game, passes the time but forgettable.",
]

# ── ML helpers ────────────────────────────────────────────────────────────────

def get_sentiment(text):
    t = str(text).strip()
    return TextBlob(t).sentiment.polarity if t else 0.0


def engineer_and_select(df):
    df['Reviews'] = df['Reviews'].fillna('')
    df['ReleaseDate']       = pd.to_datetime(df['ReleaseDate'], errors='coerce')
    df['Release_Year']      = df['ReleaseDate'].dt.year
    df['Release_Month']     = df['ReleaseDate'].dt.month
    df['Review_Length']     = df['Reviews'].apply(lambda x: len(str(x)))
    df['Review_Word_Count'] = df['Reviews'].apply(lambda x: len(str(x).split()))
    df['Review_Sentiment']  = df['Reviews'].apply(get_sentiment)
    df['Discount']          = df['PriceInitial'] - df['PriceFinal']
    df['Languages_Count']   = df['SupportedLanguages'].apply(
        lambda x: len([w for w in str(x).replace('*', '').split() if w])
        if pd.notna(x) and str(x).strip() != '' else 0)
    df['Has_FullAudio'] = df['SupportedLanguages'].apply(
        lambda x: int('*' in str(x)))

    for col in ['SteamSpyOwners', 'SteamSpyPlayersEstimate',
                'SteamSpyOwnersVariance', 'SteamSpyPlayersVariance']:
        if col in df.columns:
            df[col] = np.log1p(df[col].fillna(0))

    drop_cols = [
        'Reviews', 'ReleaseDate', 'QueryID', 'ResponseID',
        'SupportedLanguages', 'QueryName', 'ResponseName',
        'AboutText', 'DetailedDescrip', 'ShortDescrip',
        'SupportEmail', 'SupportURL', 'Website', 'HeaderImage',
        'LegalNotice', 'DRMNotice', 'ExtUserAcctNotice', 'Background',
        'PCMinReqsText', 'PCRecReqsText', 'LinuxMinReqsText',
        'LinuxRecReqsText', 'MacMinReqsText', 'MacRecReqsText'
    ]
    df.drop(columns=drop_cols, inplace=True, errors='ignore')
    df.drop(columns=df.columns[df.isna().mean() > 0.5], inplace=True)

    for c in df.select_dtypes(['int64', 'float64']).columns:
        df[c] = df[c].fillna(df[c].median())
    for c in df.select_dtypes(['object', 'string']).columns:
        df[c] = df[c].fillna(df[c].mode()[0])

    df[df.select_dtypes('bool').columns] = df.select_dtypes('bool').astype(int)
    if 'PriceCurrency' in df.columns:
        df['PriceCurrency'] = df['PriceCurrency'].astype('category').cat.codes

    df['RecommendationCount'] = pd.to_numeric(
        df['RecommendationCount'], errors='coerce').fillna(0)
    y_raw = df['RecommendationCount']
    y_log = np.log1p(y_raw)

    numeric = df.select_dtypes(['int64', 'float64']).copy()
    numeric['RC_log'] = y_log
    corr = numeric.drop(columns=['RecommendationCount']).corr()
    target_corr = corr['RC_log'].drop('RC_log').abs()
    selected = list(target_corr[target_corr > 0.1].index)

    #exclude steamspy runtime metrics bc they are measured concurrently with RecommendationCount (data leakage), the GUI should predict from pre-release characteristics
    _LEAKY = {'SteamSpyOwners', 'SteamSpyPlayersEstimate',
              'SteamSpyOwnersVariance', 'SteamSpyPlayersVariance'}
    selected = [f for f in selected if f not in _LEAKY]

    return df, selected, y_log, y_raw


def train_all_models(csv_path):
    df = pd.read_csv(csv_path)
    df, features, y_log, y_raw = engineer_and_select(df)

    X = df[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_scaled, y_log)

    lr = LinearRegression()
    lr.fit(X_scaled, y_log)

    alphas = [0.1, 1, 10, 50, 100]
    best_alpha = alphas[int(np.argmax([
        cross_val_score(Ridge(alpha=a), X_scaled, y_log, cv=5, scoring='r2').mean()
        for a in alphas
    ]))]
    ridge = Ridge(alpha=best_alpha)
    ridge.fit(X_scaled, y_log)

    xgb_m = xgb.XGBRegressor(
        n_estimators=800, learning_rate=0.02,
        subsample=0.8, colsample_bytree=0.8,
        min_child_weight=3, reg_alpha=0.1,
        random_state=42, verbosity=0)
    xgb_m.fit(X_scaled, y_log)

    models = {
        "Random Forest":     rf,
        "Linear Regression": lr,
        f"Ridge (α={best_alpha})": ridge,
        "XGBoost":           xgb_m,
    }

    #thresholds per model: 75th % of each model's predictions
    #on training data: POPULAR = top 25% of what this model predicts
    thresholds = {}
    for name, mdl in models.items():
        preds_rc = np.expm1(mdl.predict(X_scaled))
        thresholds[name] = float(np.percentile(preds_rc, 75))

    return models, scaler, features, thresholds


# ── GUI ───────────────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Game Popularity Predictor")
        self.resizable(False, False)
        self._models     = {}
        self._scaler     = None
        self._features   = None
        self._thresholds = {}
        self._build()
        self._start_training()

    def _build(self):
        pad = dict(padx=12, pady=5)

        status_frame = tk.Frame(self, relief="sunken", bd=1)
        status_frame.pack(fill="x", padx=12, pady=(10, 2))
        self._status_lbl = tk.Label(status_frame, text="Loading model, please wait…",
                                    anchor="w", padx=6, pady=3)
        self._status_lbl.pack(fill="x")

        self._progress = ttk.Progressbar(self, mode="indeterminate")
        self._progress.pack(fill="x", padx=12, pady=(0, 6))
        self._progress.start(10)

        tk.Frame(self, height=1, bg="gray").pack(fill="x", padx=12, pady=2)

        form = tk.Frame(self)
        form.pack(**pad)

        fields = [
            ("Release year:",                  "year"),
            ("Price ($):",                     "price"),
            ("Number of supported languages:", "langs"),
        ]
        self._vars = {}
        for i, (label, key) in enumerate(fields):
            tk.Label(form, text=label, anchor="w").grid(
                row=i, column=0, sticky="w", pady=3)
            v = tk.StringVar()
            tk.Entry(form, textvariable=v, width=20).grid(
                row=i, column=1, sticky="w", padx=8)
            self._vars[key] = v

        # ── Genre ────────────────────────────────────────────────────────────
        row_genre = len(fields)
        tk.Label(form, text="Primary genre:", anchor="w").grid(
            row=row_genre, column=0, sticky="w", pady=3)
        self._genre_var = tk.StringVar(value="Other")
        genre_cb = ttk.Combobox(
            form, textvariable=self._genre_var, state="readonly", width=18,
            values=["Other", "Action", "RPG", "Casual",
                    "Free-to-Play", "Massively Multiplayer"])
        genre_cb.grid(row=row_genre, column=1, sticky="w", padx=8)

        # ── Multiplayer / Co-op ───────────────────────────────────────────────
        row_mp = row_genre + 1
        tk.Label(form, text="Multiplayer:", anchor="w").grid(
            row=row_mp, column=0, sticky="w", pady=3)
        self._mp_var = tk.IntVar(value=0)
        mp_frame = tk.Frame(form)
        mp_frame.grid(row=row_mp, column=1, sticky="w", padx=8)
        tk.Radiobutton(mp_frame, text="Yes", variable=self._mp_var,
                       value=1).pack(side="left")
        tk.Radiobutton(mp_frame, text="No", variable=self._mp_var,
                       value=0).pack(side="left", padx=(8, 0))

        row_coop = row_mp + 1
        tk.Label(form, text="Co-op:", anchor="w").grid(
            row=row_coop, column=0, sticky="w", pady=3)
        self._coop_var = tk.IntVar(value=0)
        coop_frame = tk.Frame(form)
        coop_frame.grid(row=row_coop, column=1, sticky="w", padx=8)
        tk.Radiobutton(coop_frame, text="Yes", variable=self._coop_var,
                       value=1).pack(side="left")
        tk.Radiobutton(coop_frame, text="No", variable=self._coop_var,
                       value=0).pack(side="left", padx=(8, 0))

        # ── Full audio ───────────────────────────────────────────────────────
        row_audio = row_coop + 1
        tk.Label(form, text="Has full audio:", anchor="w").grid(
            row=row_audio, column=0, sticky="w", pady=3)
        self._audio_var = tk.IntVar(value=0)
        audio_frame = tk.Frame(form)
        audio_frame.grid(row=row_audio, column=1, sticky="w", padx=8)
        tk.Radiobutton(audio_frame, text="Yes", variable=self._audio_var,
                       value=1).pack(side="left")
        tk.Radiobutton(audio_frame, text="No", variable=self._audio_var,
                       value=0).pack(side="left", padx=(8, 0))

        row_rev = row_audio + 1
        tk.Label(form, text="Game review / description:", anchor="nw").grid(
            row=row_rev, column=0, sticky="nw", pady=(8, 3))

        rev_frame = tk.Frame(form)
        rev_frame.grid(row=row_rev, column=1, sticky="w", padx=8, pady=(8, 3))

        tk.Label(rev_frame, text="Quick presets:", anchor="w").pack(anchor="w")
        self._preset_var = tk.StringVar(value=SAMPLE_REVIEWS[0])
        preset_menu = ttk.Combobox(rev_frame, textvariable=self._preset_var,
                                   values=SAMPLE_REVIEWS, state="readonly", width=45)
        preset_menu.pack(anchor="w", pady=(0, 4))
        preset_menu.bind("<<ComboboxSelected>>", self._apply_preset)

        tk.Label(rev_frame, text="Or type your own:", anchor="w").pack(anchor="w")
        self._review = tk.Text(rev_frame, width=46, height=5, wrap="word",
                               relief="sunken", bd=1)
        self._review.pack(anchor="w")

        sent_frame = tk.Frame(rev_frame)
        sent_frame.pack(anchor="w", fill="x", pady=(3, 0))
        tk.Label(sent_frame, text="Detected sentiment:").pack(side="left")
        self._sent_lbl = tk.Label(sent_frame, text="—", width=12, anchor="w")
        self._sent_lbl.pack(side="left", padx=4)
        tk.Button(sent_frame, text="Refresh sentiment",
                  command=self._refresh_sentiment).pack(side="left")

        tk.Frame(self, height=1, bg="gray").pack(fill="x", padx=12, pady=6)

        model_frame = tk.Frame(self)
        model_frame.pack(anchor="w", padx=12, pady=4)
        tk.Label(model_frame, text="Model:", font=("Segoe UI", 10, "bold")).pack(
            side="left", padx=(0, 10))

        self._model_var = tk.StringVar(value="Random Forest")
        self._model_buttons = {}
        for name in ["Random Forest", "Linear Regression", "Ridge", "XGBoost"]:
            rb = tk.Radiobutton(model_frame, text=name,
                                variable=self._model_var,
                                value=name, state="disabled")
            rb.pack(side="left", padx=6)
            self._model_buttons[name] = rb

        tk.Frame(self, height=1, bg="gray").pack(fill="x", padx=12, pady=4)

        self._pred_btn = tk.Button(self, text="Predict", state="disabled",
                                   command=self._predict, width=20)
        self._pred_btn.pack(pady=8)

        self._result_lbl = tk.Label(self, text="", font=("Segoe UI", 16, "bold"))
        self._result_lbl.pack()
        self._detail_lbl = tk.Label(self, text="")
        self._detail_lbl.pack(pady=(0, 12))

    def _apply_preset(self, _event=None):
        chosen = self._preset_var.get()
        self._review.delete("1.0", "end")
        if chosen != "(none)":
            self._review.insert("1.0", chosen)
        self._refresh_sentiment()

    def _refresh_sentiment(self):
        text = self._review.get("1.0", "end-1c").strip()
        score = get_sentiment(text)
        if score > 0.1:
            label, color = f"Positive ({score:+.2f})", "green"
        elif score < -0.1:
            label, color = f"Negative ({score:+.2f})", "red"
        else:
            label, color = f"Neutral  ({score:+.2f})", "gray"
        self._sent_lbl.config(text=label, fg=color)

    def _start_training(self):
        threading.Thread(target=self._do_train, daemon=True).start()

    def _do_train(self):
        try:
            models, scaler, features, thresholds = train_all_models(CSV_PATH)
            self._models      = models
            self._scaler      = scaler
            self._features    = features
            self._thresholds  = thresholds
            self.after(0, self._train_ok)
        except Exception:
            err = traceback.format_exc()
            self.after(0, lambda: self._train_fail(err))

    def _train_ok(self):
        self._progress.stop()
        self._progress.pack_forget()
        self._status_lbl.config(text="Model ready ✓")

        model_frame = None
        for w in self.winfo_children():
            if isinstance(w, tk.Frame):
                kids = w.winfo_children()
                if kids and isinstance(kids[0], tk.Label) and \
                        kids[0].cget("text") == "Model:":
                    model_frame = w
                    break

        if model_frame:
            for c in model_frame.winfo_children():
                if isinstance(c, tk.Radiobutton):
                    c.destroy()
            self._model_var.set(list(self._models.keys())[0])
            for name in self._models:
                rb = tk.Radiobutton(model_frame, text=name,
                                    variable=self._model_var, value=name)
                rb.pack(side="left", padx=6)
                self._model_buttons[name] = rb

        self._pred_btn.config(state="normal")

    def _train_fail(self, err):
        self._progress.stop()
        self._status_lbl.config(text="Training failed — check CSV path in source.")
        messagebox.showerror("Training Error", err[:800])

    def _predict(self):
        try:
            year  = int(self._vars["year"].get())
            price = float(self._vars["price"].get())
            langs = int(self._vars["langs"].get())
        except ValueError:
            messagebox.showwarning("Input error",
                                   "Please fill in all fields with valid numbers.")
            return

        audio     = self._audio_var.get()
        mp        = self._mp_var.get()
        coop      = self._coop_var.get()
        genre     = self._genre_var.get()
        review    = self._review.get("1.0", "end-1c").strip()
        sent      = get_sentiment(review)
        rev_len   = len(review)
        rev_words = len(review.split())
        self._refresh_sentiment()

        #start with training medians for all features
        user_map = dict(FEATURE_MEDIANS)

        #derive IsFree from price
        is_free = 1 if price == 0.0 else 0

        #override with user provided values==
        user_map.update({
            "Release_Year":               year,
            "Release_Month":              6.0,
            "PriceFinal":                 price,
            "PriceInitial":               price,
            "Discount":                   0.0,
            "IsFree":                     is_free,
            "Languages_Count":            langs,
            "Has_FullAudio":              audio,
            "CategoryMultiplayer":        float(mp),
            "CategoryCoop":               float(coop),
            "GenreIsAction":              1.0 if genre == "Action"               else 0.0,
            "GenreIsRPG":                 1.0 if genre == "RPG"                  else 0.0,
            "GenreIsCasual":              1.0 if genre == "Casual"               else 0.0,
            "GenreIsFreeToPlay":          1.0 if genre == "Free-to-Play"         else 0.0,
            "GenreIsMassivelyMultiplayer":1.0 if genre == "Massively Multiplayer" else 0.0,
            "Review_Sentiment":           sent,
            "Review_Length":              rev_len,
            "Review_Word_Count":          rev_words,
        })

        row = {f: user_map.get(f, FEATURE_MEDIANS.get(f, 0.0)) for f in self._features}
        X   = pd.DataFrame([row])[self._features]
        X_s = self._scaler.transform(X)

        chosen_model = self._model_var.get()
        model        = self._models[chosen_model]
        pred_log     = model.predict(X_s)[0]
        pred_rc      = int(np.expm1(pred_log))

        threshold = self._thresholds.get(chosen_model, POPULAR_THRESHOLD)
        if pred_rc >= threshold:
            self._result_lbl.config(text="POPULAR", fg="green")
        else:
            self._result_lbl.config(text="NOT POPULAR", fg="red")
        self._detail_lbl.config(
            text=f"Estimated recommendations: ~{pred_rc:,}  |  Threshold: ~{threshold:.0f}  |  Model: {chosen_model}")


if __name__ == "__main__":
    App().mainloop()
import pandas as pd
import numpy as np
import joblib
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from textblob import TextBlob
from preprocessing_new_input import preprocess_new_data
# ================= LOAD MODELS & ASSETS =================
try:
    scaler            = joblib.load("classifcation/classification_models/scaler.pkl")
    selected_features = joblib.load("classifcation/classification_models/selected_features.pkl")
    models = {
        "Logistic Regression": joblib.load("classifcation/classification_models/logistic_model.pkl"),
        "Random Forest":       joblib.load("classifcation/classification_models/best_random_forest.pkl"),
        "SVM":                 joblib.load("classifcation/classification_models/best_svm.pkl"),
        "XGBoost":             joblib.load("classifcation/classification_models/best_xgboost.pkl"),
        "Decision Tree":       joblib.load("classifcation/classification_models/best_decision_tree.pkl"),
    }
except Exception as e:
    import sys
    print(f"Error loading models: {e}")
    sys.exit()

label_map = {0: "Low", 1: "Medium", 2: "High"}



# ================= GUI =================
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Game Popularity Predictor")
        self.root.geometry("1100x700")
        self.root.configure(bg="#1e1e2e")
        self.root.resizable(True, True)

        self.df       = None
        self.X        = None
        self.results  = None

        self._build_ui()

    def _build_ui(self):

        # ── Title ──
        tk.Label(
            self.root,
            text="🎮 Game Popularity Predictor",
            font=("Courier", 22, "bold"),
            bg="#1e1e2e", fg="#cba6f7"
        ).pack(pady=18)

        # ── STEP 1 ──────────────────────────────────────
        self._section("STEP 1 — Upload CSV File")

        self.btn_upload = tk.Button(
            self.root, text="📂 Upload CSV",
            font=("Courier", 12, "bold"),
            bg="#cba6f7", fg="#1e1e2e",
            relief="flat", cursor="hand2",
            padx=20, pady=8,
            command=self.upload_file
        )
        self.btn_upload.pack(pady=5)

        self.lbl_file = tk.Label(
            self.root, text="No file selected",
            font=("Courier", 10),
            bg="#1e1e2e", fg="#6c7086"
        )
        self.lbl_file.pack()

        # ── STEP 2 ──────────────────────────────────────
        self._section("STEP 2 — Preprocess Data")

        self.btn_preprocess = tk.Button(
            self.root, text="⚙️ Run Preprocessing",
            font=("Courier", 12, "bold"),
            bg="#f9e2af", fg="#1e1e2e",
            relief="flat", cursor="hand2",
            padx=20, pady=8,
            state="disabled",
            command=self.run_preprocessing
        )
        self.btn_preprocess.pack(pady=5)

        self.lbl_preprocess = tk.Label(
            self.root, text="",
            font=("Courier", 10),
            bg="#1e1e2e", fg="#6c7086"
        )
        self.lbl_preprocess.pack()

        # ── STEP 3 ──────────────────────────────────────
        self._section("STEP 3 — Predict & View Results")

        self.btn_predict = tk.Button(
            self.root, text="⚡ Run Predictions",
            font=("Courier", 12, "bold"),
            bg="#a6e3a1", fg="#1e1e2e",
            relief="flat", cursor="hand2",
            padx=20, pady=8,
            state="disabled",
            command=self.run_predictions
        )
        self.btn_predict.pack(pady=5)

        # ── Table ───────────────────────────────────────
        frame = tk.Frame(self.root, bg="#1e1e2e")
        frame.pack(fill="both", expand=True, padx=20, pady=8)

        scroll_y = ttk.Scrollbar(frame, orient="vertical")
        scroll_x = ttk.Scrollbar(frame, orient="horizontal")
        scroll_y.pack(side="right", fill="y")
        scroll_x.pack(side="bottom", fill="x")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview",
            background="#313244", foreground="#cdd6f4",
            rowheight=26, fieldbackground="#313244",
            font=("Courier", 10)
        )
        style.configure("Treeview.Heading",
            background="#cba6f7", foreground="#1e1e2e",
            font=("Courier", 10, "bold")
        )
        style.map("Treeview", background=[("selected", "#45475a")])

        cols = ["#", "Actual"] + list(models.keys())
        self.tree = ttk.Treeview(
            frame, columns=cols, show="headings",
            yscrollcommand=scroll_y.set,
            xscrollcommand=scroll_x.set
        )
        for col in cols:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=150, anchor="center")
        self.tree.column("#", width=50)
        self.tree.pack(fill="both", expand=True)
        scroll_y.config(command=self.tree.yview)
        scroll_x.config(command=self.tree.xview)

        # ── Bottom bar ──────────────────────────────────
        bottom = tk.Frame(self.root, bg="#181825")
        bottom.pack(fill="x", side="bottom")

        self.lbl_status = tk.Label(
            bottom, text="Ready",
            font=("Courier", 10),
            bg="#181825", fg="#6c7086",
            anchor="w", padx=10
        )
        self.lbl_status.pack(side="left", pady=4)

        tk.Button(
            bottom, text="💾 Save Results",
            font=("Courier", 10, "bold"),
            bg="#89b4fa", fg="#1e1e2e",
            relief="flat", cursor="hand2",
            padx=12, pady=4,
            command=self.save_results
        ).pack(side="right", padx=10, pady=4)

    def _section(self, text):
        tk.Label(
            self.root, text=text,
            font=("Courier", 11, "bold"),
            bg="#1e1e2e", fg="#89dceb",
            anchor="w", padx=30
        ).pack(fill="x", pady=(10, 0))

    # ── STEP 1: Upload ──────────────────────────────────
    def upload_file(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            self.df = pd.read_csv(path)
            name = path.replace("\\", "/").split("/")[-1]
            self.lbl_file.config(
                text=f"✓ {name}  ({len(self.df)} rows)",
                fg="#a6e3a1"
            )
            self.lbl_status.config(text=f"File loaded: {len(self.df)} rows")
            self.btn_preprocess.config(state="normal")
            # reset downstream
            self.X = None
            self.results = None
            self.btn_predict.config(state="disabled")
            self.lbl_preprocess.config(text="")
            for row in self.tree.get_children():
                self.tree.delete(row)
        except Exception as e:
            messagebox.showerror("Error", f"Could not read file:\n{e}")

    # ── STEP 2: Preprocess ──────────────────────────────
    def run_preprocessing(self):
        if self.df is None:
            return
        self.lbl_status.config(text="Preprocessing...")
        self.root.update()
        try:
            self.X = preprocess_new_data(self.df)
            self.lbl_preprocess.config(
                text=f"✓ Preprocessing done — {self.X.shape[0]} rows, {self.X.shape[1]} features",
                fg="#a6e3a1"
            )
            self.lbl_status.config(text="Preprocessing complete")
            self.btn_predict.config(state="normal")
        except Exception as e:
            messagebox.showerror("Preprocessing Error", str(e))
            self.lbl_status.config(text="Preprocessing failed")

    # ── STEP 3: Predict ─────────────────────────────────
    def run_predictions(self):
        if self.X is None:
            return

        self.lbl_status.config(text="Running predictions...")
        self.root.update()

        # check for actual column
        actual_col = None
        for col in ['GamePopularity', 'Popularity', 'Label']:
            if col in self.df.columns:
                actual_col = col
                break

        # predict with all models
        self.results = pd.DataFrame()
        for model_name, model in models.items():
            preds = model.predict(self.X)
            self.results[model_name] = [label_map[int(p)] for p in preds]

        if actual_col:
            self.results.insert(0, "Actual", self.df[actual_col].values)
        else:
            self.results.insert(0, "Actual", "N/A")

        # clear old rows
        for row in self.tree.get_children():
            self.tree.delete(row)

        # color tags
        color_map = {
            "Low":    "#f38ba8",
            "Medium": "#fab387",
            "High":   "#a6e3a1"
        }
        for label, color in color_map.items():
            self.tree.tag_configure(label, background=color, foreground="#1e1e2e")

        # fill table
        for i, row in self.results.iterrows():
            vals = [i + 1, row["Actual"]] + [row[m] for m in models.keys()]
            first_pred = row[list(models.keys())[0]]
            tag = first_pred if first_pred in color_map else ""
            self.tree.insert("", "end", values=vals, tags=(tag,))

        self.lbl_status.config(
            text=f"Done — {len(self.results)} predictions completed"
        )

    # ── Save ────────────────────────────────────────────
    def save_results(self):
        if self.results is None:
            messagebox.showwarning("Warning", "No predictions to save yet.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if path:
            self.results.to_csv(path, index=False)
            self.lbl_status.config(text=f"Saved to {path}")
            messagebox.showinfo("Saved", f"Results saved to:\n{path}")


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
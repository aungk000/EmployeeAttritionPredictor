from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import joblib
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import pandas as pd
import ttkbootstrap as ttk
from ttkbootstrap.constants import *

from train2m import (
    DEFAULT_ALLOWANCE_MMK,
    EXPECTED_COLUMNS,
    SALARY_SCALE as DEFAULT_SALARY_SCALE,
    compute_salary_mmk,
    enrich_compensation_features,
    normalize_rank,
    train_attrition_model,
)

matplotlib.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "attrition_model.joblib"
RESULTS_CSV_PATH = BASE_DIR / "prediction_results.csv"

REQUIRED_TRAIN_FIELDS = [
    "Emp_ID",
    "Age",
    "Department",
    "Rank",
    "Tenure_Years",
    "Years_Since_Promotion",
    "Other_Income_MMK",
    "Overtime_Hours_Monthly",
    "Job_Satisfaction_1to10",
    "WorkLife_Balance_1to10",
    "Manager_Support_1to10",
    "Marital_Status",
    "Education_Status",
    "Skill_1to5",
    "Promotion_Opportunity_1to10",
    "External_Job_Availability",
    "Attrition",
]

DEPARTMENTS = [
    "M&E",
    "Admin",
    "Accounts",
    "Planning",
    "Audit",
    "IT_M&E",
    "Training",
    "HQ",
]
MARITAL_CHOICES = ["Single", "Married", "Divorced"]
EDU_CHOICES = ["Diploma", "Bachelor", "Master", "Ph.D"]
EXT_JOB_CHOICES = ["Low", "Medium", "High"]

MODEL_TYPE_OPTIONS = {
    "Random Forest (RF)": "rf",
    "XGBoost (XGB)": "xgb",
    "Ensemble (RF + XGB)": "ensemble",
}


def decision_tier_label(leave_pct: float) -> str:
    if leave_pct >= 65.0:
        return "High Risk - ကြိုတင်ဆွေးနွေး/ထိန်းသိမ်းရန်"
    if leave_pct >= 40.0:
        return "Medium Risk - စောင့်ကြည့်/အခွင့်အလမ်းညှိနှိုင်းရန်"
    return "Low Risk - ပုံမှန်ဆက်လက်စောင့်ကြည့်ရန်"


def build_decision_action(
    p1: float,
    p2: float | None,
    name1: str,
    name2: str | None,
) -> tuple[float, str]:
    if p2 is None or not name2:
        tier = decision_tier_label(p1)
        return p1, f"{tier} ({name1}: {p1:.1f}%)"

    if p1 >= p2:
        higher_pct = p1
        higher_label = f"{name1} ပိုမြင့် ({p1:.1f}% vs {p2:.1f}%)"
    else:
        higher_pct = p2
        higher_label = f"{name2} ပိုမြင့် ({p2:.1f}% vs {p1:.1f}%)"

    tier = decision_tier_label(higher_pct)
    return higher_pct, f"{tier} | {higher_label}"


def _extract_estimator_importances(clf, n_features: int) -> np.ndarray | None:
    if hasattr(clf, "feature_importances_"):
        arr = np.asarray(clf.feature_importances_, dtype=float)
        if arr.size == n_features:
            return arr

    if hasattr(clf, "named_estimators_"):
        collected: list[np.ndarray] = []
        for est in clf.named_estimators_.values():
            if hasattr(est, "feature_importances_"):
                arr = np.asarray(est.feature_importances_, dtype=float)
                if arr.size == n_features:
                    collected.append(arr)
        if collected:
            return np.mean(collected, axis=0)

    return None


def _get_feature_importance_map(pipeline) -> dict[str, float]:
    importance_map: dict[str, float] = {}
    try:
        prep = pipeline.named_steps.get("prep")
        clf = pipeline.named_steps.get("clf")
        if prep is None or clf is None:
            return importance_map

        feature_names = prep.get_feature_names_out()
        importances = _extract_estimator_importances(clf, len(feature_names))
        if importances is None:
            return importance_map

        for full_name, imp in zip(feature_names, importances):
            if "__" in full_name:
                _, raw_name = full_name.split("__", 1)
            else:
                raw_name = full_name

            base_col = raw_name
            for cat_col in [
                "Department",
                "Rank",
                "Marital_Status",
                "Education_Status",
                "External_Job_Availability",
            ]:
                if raw_name == cat_col or raw_name.startswith(f"{cat_col}_"):
                    base_col = cat_col
                    break

            importance_map[base_col] = importance_map.get(base_col, 0.0) + float(imp)
    except Exception:
        pass
    return importance_map


def explain_attrition_reasons(row: pd.Series, leave_pct: float, importance_map: dict[str, float]) -> str:
    if leave_pct < 25.0:
        return "ထွက်နိုင်ခြေ နည်းပါးသည် (အဓိက ဖိအား/အားနည်းချက် မတွေ့ရပါ)"

    candidates: list[tuple[float, str]] = []

    job_sat = float(row.get("Job_Satisfaction_1to10", 7))
    wlb = float(row.get("WorkLife_Balance_1to10", 7))
    mgr_sup = float(row.get("Manager_Support_1to10", 7))
    promo_opp = float(row.get("Promotion_Opportunity_1to10", 6))
    yrs_promo = float(row.get("Years_Since_Promotion", 0))
    overtime = float(row.get("Overtime_Hours_Monthly", 0))
    ext_job = str(row.get("External_Job_Availability", "Medium")).strip()
    total_inc = float(row.get("Total_Income_MMK", 0))
    other_inc = float(row.get("Other_Income_MMK", 0))
    tenure = float(row.get("Tenure_Years", 0))

    if job_sat <= 4:
        candidates.append((importance_map.get("Job_Satisfaction_1to10", 0.12) + (5 - job_sat) * 0.02, "လုပ်ငန်းကျေနပ်မှု နည်းခြင်း"))
    if wlb <= 4:
        candidates.append((importance_map.get("WorkLife_Balance_1to10", 0.10) + (5 - wlb) * 0.02, "လုပ်ငန်း/ဘဝ မျှတမှု နည်းခြင်း"))
    if mgr_sup <= 4:
        candidates.append((importance_map.get("Manager_Support_1to10", 0.10) + (5 - mgr_sup) * 0.02, "ကြီးကြပ်သူ ပံ့ပိုးမှု နည်းခြင်း"))
    if promo_opp <= 4:
        candidates.append((importance_map.get("Promotion_Opportunity_1to10", 0.10) + (5 - promo_opp) * 0.02, "ရာထူးတိုး အခွင့်အလမ်း နည်းခြင်း"))
    if yrs_promo >= 4:
        candidates.append((importance_map.get("Years_Since_Promotion", 0.10) + min(yrs_promo, 10) * 0.01, f"ရာထူးတိုးမရတာ {yrs_promo:g} နှစ် ကြာခြင်း"))
    if overtime >= 35:
        candidates.append((importance_map.get("Overtime_Hours_Monthly", 0.10) + min(overtime, 120) * 0.0005, f"လစဉ် OT {overtime:g} နာရီ များခြင်း"))
    if ext_job == "High":
        candidates.append((importance_map.get("External_Job_Availability", 0.10) + 0.03, "ပြင်ပအလုပ်အကိုင် အခွင့်အလမ်း များနေခြင်း"))
    if total_inc < 380000:
        candidates.append((importance_map.get("Total_Income_MMK", 0.08) + 0.02, "စုစုပေါင်းဝင်ငွေ နည်းနေခြင်း"))
    if other_inc == 0 and total_inc < 420000:
        candidates.append((importance_map.get("Other_Income_MMK", 0.05) + 0.01, "အပိုဝင်ငွေ မရှိခြင်း"))
    if tenure <= 2 and leave_pct >= 40.0:
        candidates.append((importance_map.get("Tenure_Years", 0.07) + 0.01, "လုပ်သက်နုနယ်သေးခြင်း"))

    candidates.sort(key=lambda x: x[0], reverse=True)
    top_reasons = [reason for _, reason in candidates[:3]]

    if top_reasons:
        return "၊ ".join(top_reasons)

    ranked_cols = sorted(importance_map.items(), key=lambda x: x[1], reverse=True)
    fallback_labels = {
        "Job_Satisfaction_1to10": "လုပ်ငန်းကျေနပ်မှု အခြေအနေ",
        "WorkLife_Balance_1to10": "လုပ်ငန်း/ဘဝ မျှတမှု",
        "Manager_Support_1to10": "ကြီးကြပ်သူ ပံ့ပိုးမှု",
        "Promotion_Opportunity_1to10": "ရာထူးတိုး အခွင့်အလမ်း",
        "Years_Since_Promotion": "ရာထူးတိုးကာလ",
        "Overtime_Hours_Monthly": "OT နာရီ",
        "External_Job_Availability": "ပြင်ပအလုပ်အကိုင် အခြေအနေ",
        "Total_Income_MMK": "စုစုပေါင်းဝင်ငွေ",
        "Monthly_Salary_MMK": "လစာနှုန်း",
        "Tenure_Years": "လုပ်သက်",
        "Age": "အသက်",
        "Rank": "ရာထူး",
        "Department": "ဌာန",
    }
    top_cols = [fallback_labels.get(col, col) for col, _ in ranked_cols[:2]]
    if top_cols:
        return f"Model ၏ အဓိက သက်ရောက်မှုရှိသော အချက်များ ({'၊ '.join(top_cols)})"
    return "ထွက်နိုင်ခြေ သင့်တင့်/ရှိနေသည် (စာရင်းအင်း ခန့်မှန်းချက်အရ)"


def validate_and_load_training_csv(
    csv_path: Path,
    salary_scale: dict,
) -> tuple[bool, pd.DataFrame | None, list[str]]:
    issues: list[str] = []

    try:
        raw_df = pd.read_csv(csv_path)
    except Exception as exc:
        return False, None, [f"CSV ဖိုင်ကို ဖတ်မရပါ: {exc}"]

    if raw_df.empty:
        return False, None, ["CSV ဖိုင်ထဲတွင် data row များ မရှိပါ။"]

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if "Rank" not in df.columns and len(df.columns) == len(EXPECTED_COLUMNS):
        issues.append(
            "CSV တွင် column header များ မပါဝင်ပါ။ ပထမဆုံး row တွင် သတ်မှတ်ထားသော column အမည်များ ထည့်သွင်းပါ။"
        )
        return False, None, issues

    allowed_cols = set(EXPECTED_COLUMNS) | {"Total_Income_MMK"}
    extra_cols = [c for c in df.columns if c not in allowed_cols]
    if extra_cols:
        issues.append(f"သတ်မှတ်ထားသော field စာရင်းတွင် မပါဝင်သော column များ တွေ့ရှိပါသည်: {extra_cols}")

    missing_cols = [c for c in REQUIRED_TRAIN_FIELDS if c not in df.columns]
    if missing_cols:
        issues.append(f"လိုအပ်သော field များ လိုနေပါသည်: {missing_cols}")

    if issues:
        return False, None, issues

    df["Rank"] = df["Rank"].map(normalize_rank)
    invalid_ranks = sorted({r for r in df["Rank"].dropna() if r not in salary_scale})
    if invalid_ranks:
        issues.append(
            f"Salary scale တွင် မရှိသော Rank အမည်များ ပါဝင်နေပါသည်: {invalid_ranks}"
        )

    numeric_checks = [
        ("Age", 18, 65),
        ("Tenure_Years", 0.0, 50.0),
        ("Years_Since_Promotion", 0.0, 40.0),
        ("Other_Income_MMK", 0.0, 100_000_000.0),
        ("Overtime_Hours_Monthly", 0.0, 400.0),
        ("Job_Satisfaction_1to10", 1, 10),
        ("WorkLife_Balance_1to10", 1, 10),
        ("Manager_Support_1to10", 1, 10),
        ("Skill_1to5", 1, 5),
        ("Promotion_Opportunity_1to10", 1, 10),
    ]
    for col, low, high in numeric_checks:
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        if numeric_series.isna().any():
            issues.append(f"'{col}' column တွင် ဂဏန်းမဟုတ်သော/လွတ်နေသော တန်ဖိုးများ ပါဝင်နေပါသည်။")
        elif ((numeric_series < low) | (numeric_series > high)).any():
            issues.append(f"'{col}' တန်ဖိုးများသည် {low} မှ {high} အတွင်း ရှိရပါမည်။")
        else:
            df[col] = numeric_series

    cat_checks = {
        "Marital_Status": set(MARITAL_CHOICES),
        "Education_Status": set(EDU_CHOICES),
        "External_Job_Availability": set(EXT_JOB_CHOICES),
        "Attrition": {"Yes", "No"},
    }
    for col, valid_set in cat_checks.items():
        vals = df[col].astype(str).str.strip()
        bad_vals = sorted({v for v in vals if v not in valid_set})
        if bad_vals:
            issues.append(
                f"'{col}' column တွင် ခွင့်ပြုထားသော တန်ဖိုးများ {sorted(valid_set)} နှင့် မကိုက်ညီသော တန်ဖိုးများ ပါဝင်နေပါသည်: {bad_vals}"
            )
        else:
            df[col] = vals

    if issues:
        return False, None, issues

    return True, df, []


class AttritionDesktopApp:
    def __init__(self, root: ttk.Window) -> None:
        self.root = root
        self.root.title("ဝန်ထမ်းထွက်နှုန်း ခန့်မှန်းရေးစနစ် (Employee Attrition Predictor)")
        self.root.geometry("1460x880")
        self.root.minsize(1160, 740)

        self.font_family = self._detect_font()
        self._configure_fonts()

        self.loaded_artifacts: dict[str, dict] = {}
        self.salary_scale: dict = dict(DEFAULT_SALARY_SCALE)

        self.queued_records: list[dict] = []
        self.last_scored_df: pd.DataFrame = pd.DataFrame()
        self.validated_train_df: pd.DataFrame | None = None

        self._build_ui()
        self._refresh_model_list()

        initial_model = DEFAULT_MODEL_PATH if DEFAULT_MODEL_PATH.exists() else self._find_first_joblib()
        if initial_model:
            self._load_model_into_slot(initial_model, slot=1, show_alert=False)

        self._refresh_salary_preview()
        self._update_next_emp_id()
        self._refresh_dashboard()

    def _detect_font(self) -> str:
        available = set(tk.font.families(self.root))
        for candidate in ("Pyidaungsu", "Myanmar Text", "Noto Sans Myanmar", "Segoe UI"):
            if candidate in available:
                return candidate
        return "TkDefaultFont"

    def _configure_fonts(self) -> None:
        style = ttk.Style()
        style.configure(".", font=(self.font_family, 10))
        style.configure("TButton", font=(self.font_family, 10, "bold"))
        style.configure("TLabel", font=(self.font_family, 10))
        style.configure("TLabelframe.Label", font=(self.font_family, 10, "bold"))
        style.configure("TNotebook.Tab", font=(self.font_family, 10, "bold"), padding=(14, 6))
        style.configure("Treeview", font=(self.font_family, 9), rowheight=28)
        style.configure("Treeview.Heading", font=(self.font_family, 9, "bold"))

    def _find_first_joblib(self) -> Path | None:
        files = sorted(BASE_DIR.glob("*.joblib"))
        return files[0] if files else None

    def _refresh_model_list(self) -> list[str]:
        joblib_files = sorted(BASE_DIR.glob("*.joblib"))
        names = [p.name for p in joblib_files]
        for extra_name in self.loaded_artifacts:
            if extra_name not in names:
                names.append(extra_name)

        if hasattr(self, "cmb_model_1"):
            self.cmb_model_1["values"] = names
            if not self.var_model_1.get() and names:
                self.var_model_1.set(names[0])

        if hasattr(self, "cmb_model_2"):
            self.cmb_model_2["values"] = ["(None)"] + names
            if not self.var_model_2.get():
                self.var_model_2.set("(None)")

        self._update_header_model_status()
        return names

    def _resolve_model_path(self, name: str) -> Path | None:
        cleaned = (name or "").strip()
        if not cleaned or cleaned == "(None)":
            return None
        if cleaned in self.loaded_artifacts and "path" in self.loaded_artifacts[cleaned]:
            return Path(self.loaded_artifacts[cleaned]["path"])
        candidate = BASE_DIR / cleaned
        return candidate if candidate.exists() else Path(cleaned)

    def _load_artifact_from_path(self, model_path: Path) -> dict:
        artifact = joblib.load(model_path)
        if not isinstance(artifact, dict) or "pipeline" not in artifact:
            raise ValueError("Invalid model artifact format.")
        record = {
            "path": model_path,
            "name": model_path.name,
            "pipeline": artifact["pipeline"],
            "model_type": str(artifact.get("model_type", "rf")).upper(),
            "feature_columns": list(artifact.get("feature_columns", [])),
            "salary_scale": dict(artifact.get("salary_scale", DEFAULT_SALARY_SCALE)),
        }
        self.loaded_artifacts[model_path.name] = record
        if record["salary_scale"]:
            self.salary_scale = dict(record["salary_scale"])
            ranks = list(self.salary_scale.keys())
            if hasattr(self, "cmb_rank"):
                current_rank = self.var_rank.get()
                self.cmb_rank["values"] = ranks
                if current_rank not in ranks and ranks:
                    self.var_rank.set(ranks[0])
            self._refresh_salary_preview()
        return record

    def _load_model_into_slot(self, model_path: Path, slot: int, show_alert: bool = True) -> bool:
        try:
            rec = self._load_artifact_from_path(model_path)
            self._refresh_model_list()
            if slot == 1:
                self.var_model_1.set(rec["name"])
            else:
                self.var_model_2.set(rec["name"])
            self._update_header_model_status()
            if show_alert:
                messagebox.showinfo(
                    "Model ရွေးချယ်ပြီးပါပြီ",
                    f"Slot {slot} အတွက် Model:\n{model_path}\nType: {rec['model_type']}",
                )
            return True
        except Exception as exc:
            self.lbl_model_status.configure(text="Model Load Error", bootstyle=DANGER)
            if show_alert:
                messagebox.showerror("Model ဖတ်မရပါ", f"{model_path.name} ကို ဖတ်၍ မရပါ:\n{exc}")
            return False

    def _update_header_model_status(self) -> None:
        if not hasattr(self, "lbl_model_status"):
            return
        m1 = self.var_model_1.get().strip() if hasattr(self, "var_model_1") else ""
        m2 = self.var_model_2.get().strip() if hasattr(self, "var_model_2") else ""
        active_names = [n for n in [m1, m2] if n and n != "(None)"]
        if not active_names:
            self.lbl_model_status.configure(text="No Model Loaded", bootstyle=DANGER)
        elif len(active_names) == 1:
            self.lbl_model_status.configure(text=f"Active Model: {active_names[0]}", bootstyle=SUCCESS)
        else:
            self.lbl_model_status.configure(
                text=f"Active Models (2): {active_names[0]} vs {active_names[1]}",
                bootstyle=SUCCESS,
            )

    def _on_model_slot_changed(self, slot: int) -> None:
        chosen_1 = self.var_model_1.get().strip()
        chosen_2 = self.var_model_2.get().strip()

        if chosen_1 and chosen_2 and chosen_1 != "(None)" and chosen_1 == chosen_2:
            messagebox.showwarning(
                "Model တူနေပါသည်",
                "နှိုင်းယှဉ်ရန် Model 1 နှင့် Model 2 ကို မတူညီသော Model နှစ်ခု ရွေးချယ်ပါ (သို့မဟုတ် Model 2 ကို '(None)' ထားပါ)။",
            )
            if slot == 2:
                self.var_model_2.set("(None)")
            else:
                self.var_model_1.set("")

        target_name = chosen_1 if slot == 1 else chosen_2
        path = self._resolve_model_path(target_name)
        if path and path.exists():
            try:
                self._load_artifact_from_path(path)
            except Exception as exc:
                messagebox.showerror("Model ဖတ်မရပါ", f"{path.name} ကို ဖတ်၍ မရပါ:\n{exc}")
        self._update_header_model_status()

    def _browse_model_for_slot(self, slot: int) -> None:
        file_path = filedialog.askopenfilename(
            initialdir=str(BASE_DIR),
            title=f"Model {slot} (.joblib) ဖိုင် ရွေးချယ် / Upload လုပ်ရန်",
            filetypes=[("Joblib Model files", "*.joblib"), ("All files", "*.*")],
        )
        if file_path:
            self._load_model_into_slot(Path(file_path), slot=slot, show_alert=True)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill=BOTH, expand=YES)

        header = ttk.Frame(outer)
        header.pack(fill=X, pady=(0, 8))

        ttk.Label(
            header,
            text="ဝန်ထမ်းထွက်နှုန်း ခန့်မှန်းခြင်းနှင့် ထိန်းသိမ်းမှု အကြံပြုစနစ်",
            font=(self.font_family, 15, "bold"),
            bootstyle=PRIMARY,
        ).pack(side=LEFT)

        self.lbl_model_status = ttk.Label(
            header,
            text="No Model Loaded",
            font=(self.font_family, 9, "bold"),
            bootstyle=DANGER,
        )
        self.lbl_model_status.pack(side=RIGHT)

        self.notebook = ttk.Notebook(outer)
        self.notebook.pack(fill=BOTH, expand=YES)

        self.tab_entry = ttk.Frame(self.notebook, padding=12)
        self.tab_predict = ttk.Frame(self.notebook, padding=10)
        self.tab_dashboard = ttk.Frame(self.notebook, padding=12)
        self.tab_train = ttk.Frame(self.notebook, padding=12)

        self.notebook.add(self.tab_entry, text="  ၁။ ဝန်ထမ်းအချက်အလက်ထည့်သွင်းခြင်း  ")
        self.notebook.add(self.tab_predict, text="  ၂။ ခန့်မှန်းခြင်း  ")
        self.notebook.add(self.tab_dashboard, text="  ၃။ Dashboard  ")
        self.notebook.add(self.tab_train, text="  ၄။ Train model  ")

        self._build_entry_tab(self.tab_entry)
        self._build_predict_tab(self.tab_predict)
        self._build_dashboard_tab(self.tab_dashboard)
        self._build_train_tab(self.tab_train)

    def _build_entry_tab(self, parent: ttk.Frame) -> None:
        csv_card = ttk.Labelframe(
            parent,
            text="ရှိပြီးသား ဝန်ထမ်း CSV ဖိုင် Upload လုပ်၍ စာရင်းထဲ ထည့်သွင်းခြင်း",
            padding=10,
        )
        csv_card.pack(fill=X, pady=(0, 10))
        csv_card.columnconfigure(1, weight=1)

        self.var_entry_csv = tk.StringVar()
        ttk.Label(csv_card, text="CSV ဖိုင်:").grid(row=0, column=0, sticky=W, padx=(0, 8))
        ttk.Entry(csv_card, textvariable=self.var_entry_csv).grid(row=0, column=1, sticky=EW, padx=(0, 8))
        ttk.Button(
            csv_card,
            text="CSV ရွေးမည်",
            command=self._browse_entry_csv,
            bootstyle="info-outline",
        ).grid(row=0, column=2, padx=(0, 6))
        ttk.Button(
            csv_card,
            text="CSV မှ ဝန်ထမ်းများ ထည့်မည်",
            command=self._import_csv_to_queue,
            bootstyle=SUCCESS,
        ).grid(row=0, column=3)

        form_box = ttk.Labelframe(parent, text="ဝန်ထမ်း အချက်အလက် Form", padding=12)
        form_box.pack(fill=BOTH, expand=YES)

        canvas = tk.Canvas(form_box, highlightthickness=0)
        scrollbar = ttk.Scrollbar(form_box, orient=VERTICAL, command=canvas.yview)
        scroll_frame = ttk.Frame(canvas)

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas_window = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.bind(
            "<Configure>",
            lambda e: canvas.itemconfig(canvas_window, width=e.width),
        )
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind_all(
            "<MouseWheel>",
            lambda event: canvas.yview_scroll(int(-1 * (event.delta / 120)), "units"),
        )

        canvas.pack(side=LEFT, fill=BOTH, expand=YES)
        scrollbar.pack(side=RIGHT, fill=Y)

        self.var_emp_id = tk.StringVar()
        self.var_age = tk.IntVar(value=32)
        self.var_dept = tk.StringVar(value=DEPARTMENTS[0])
        self.var_rank = tk.StringVar(value=list(DEFAULT_SALARY_SCALE.keys())[0])
        self.var_tenure = tk.DoubleVar(value=5.0)
        self.var_yrs_promo = tk.DoubleVar(value=2.0)
        self.var_other_inc = tk.IntVar(value=0)
        self.var_overtime = tk.IntVar(value=10)
        self.var_job_sat = tk.IntVar(value=7)
        self.var_wlb = tk.IntVar(value=7)
        self.var_mgr_sup = tk.IntVar(value=7)
        self.var_marital = tk.StringVar(value="Married")
        self.var_edu = tk.StringVar(value="Bachelor")
        self.var_skill = tk.IntVar(value=3)
        self.var_promo_opp = tk.IntVar(value=6)
        self.var_ext_job = tk.StringVar(value="Medium")

        self.lbl_base_sal = ttk.Label(scroll_frame, text="0 ကျပ်", font=(self.font_family, 10, "bold"))
        self.lbl_allow = ttk.Label(
            scroll_frame,
            text=f"{DEFAULT_ALLOWANCE_MMK:,} ကျပ်",
            font=(self.font_family, 10, "bold"),
        )
        self.lbl_total_inc = ttk.Label(
            scroll_frame,
            text=f"{DEFAULT_ALLOWANCE_MMK:,} ကျပ်",
            font=(self.font_family, 10, "bold"),
            bootstyle=INFO,
        )

        scroll_frame.columnconfigure(0, weight=0, minsize=260)
        scroll_frame.columnconfigure(1, weight=1, minsize=280)

        row = 0

        def add_row(label_txt: str, widget: tk.Widget, r: int) -> None:
            ttk.Label(scroll_frame, text=label_txt).grid(
                row=r, column=0, sticky=W, pady=5, padx=(0, 12)
            )
            widget.grid(row=r, column=1, sticky=EW, pady=5, padx=(0, 8))

        add_row("Emp_ID (ဝန်ထမ်းကုဒ်)", ttk.Entry(scroll_frame, textvariable=self.var_emp_id), row)
        row += 1
        add_row("Age (အသက် 18-65)", ttk.Spinbox(scroll_frame, from_=18, to=65, textvariable=self.var_age), row)
        row += 1
        add_row(
            "Department (ဌာန)",
            ttk.Combobox(scroll_frame, values=DEPARTMENTS, textvariable=self.var_dept, state="readonly"),
            row,
        )
        row += 1

        self.cmb_rank = ttk.Combobox(
            scroll_frame,
            values=list(self.salary_scale.keys()),
            textvariable=self.var_rank,
            state="readonly",
        )
        self.cmb_rank.bind("<<ComboboxSelected>>", lambda _e: self._refresh_salary_preview())
        add_row("Rank (ရာထူး)", self.cmb_rank, row)
        row += 1

        add_row(
            "Tenure_Years (လုပ်သက် နှစ်)",
            ttk.Spinbox(scroll_frame, from_=0.0, to=45.0, increment=0.5, textvariable=self.var_tenure),
            row,
        )
        row += 1

        promo_sb = ttk.Spinbox(
            scroll_frame,
            from_=0.0,
            to=30.0,
            increment=1.0,
            textvariable=self.var_yrs_promo,
            command=self._refresh_salary_preview,
        )
        promo_sb.bind("<KeyRelease>", lambda _e: self._refresh_salary_preview())
        add_row("Years_Since_Promotion (ရာထူးတိုးပြီး နှစ်)", promo_sb, row)
        row += 1

        other_inc_ent = ttk.Entry(scroll_frame, textvariable=self.var_other_inc)
        other_inc_ent.bind("<KeyRelease>", lambda _e: self._refresh_salary_preview())
        add_row("Other_Income_MMK (အခြားဝင်ငွေ)", other_inc_ent, row)
        row += 1

        sal_card = ttk.Labelframe(scroll_frame, text="လစာနှင့် ဝင်ငွေ တွက်ချက်မှု (Auto)", padding=8)
        sal_card.grid(row=row, column=0, columnspan=2, sticky=EW, pady=6, padx=(0, 8))
        sal_card.columnconfigure(1, weight=1)
        ttk.Label(sal_card, text="မူလလစာ (Monthly Salary):").grid(row=0, column=0, sticky=W)
        self.lbl_base_sal.grid(row=0, column=1, sticky=E)
        ttk.Label(sal_card, text="ထောက်ပံ့ကြေး (Allowance):").grid(row=1, column=0, sticky=W)
        self.lbl_allow.grid(row=1, column=1, sticky=E)
        ttk.Label(sal_card, text="စုစုပေါင်းဝင်ငွေ (Total Income):").grid(row=2, column=0, sticky=W)
        self.lbl_total_inc.grid(row=2, column=1, sticky=E)
        row += 1

        add_row(
            "Overtime_Hours_Monthly (OT နာရီ)",
            ttk.Spinbox(scroll_frame, from_=0, to=200, textvariable=self.var_overtime),
            row,
        )
        row += 1
        add_row(
            "Job_Satisfaction_1to10 (လုပ်ငန်းကျေနပ်မှု)",
            ttk.Spinbox(scroll_frame, from_=1, to=10, textvariable=self.var_job_sat),
            row,
        )
        row += 1
        add_row(
            "WorkLife_Balance_1to10 (လုပ်ငန်း/ဘဝ မျှတမှု)",
            ttk.Spinbox(scroll_frame, from_=1, to=10, textvariable=self.var_wlb),
            row,
        )
        row += 1
        add_row(
            "Manager_Support_1to10 (ကြီးကြပ်သူ ပံ့ပိုးမှု)",
            ttk.Spinbox(scroll_frame, from_=1, to=10, textvariable=self.var_mgr_sup),
            row,
        )
        row += 1
        add_row(
            "Marital_Status (အိမ်ထောင်ရေး)",
            ttk.Combobox(scroll_frame, values=MARITAL_CHOICES, textvariable=self.var_marital, state="readonly"),
            row,
        )
        row += 1
        add_row(
            "Education_Status (ပညာအရည်အချင်း)",
            ttk.Combobox(scroll_frame, values=EDU_CHOICES, textvariable=self.var_edu, state="readonly"),
            row,
        )
        row += 1
        add_row(
            "Skill_1to5 (ကျွမ်းကျင်မှု အဆင့်)",
            ttk.Spinbox(scroll_frame, from_=1, to=5, textvariable=self.var_skill),
            row,
        )
        row += 1
        add_row(
            "Promotion_Opportunity_1to10 (ရာထူးတိုး အခွင့်အလမ်း)",
            ttk.Spinbox(scroll_frame, from_=1, to=10, textvariable=self.var_promo_opp),
            row,
        )
        row += 1
        add_row(
            "External_Job_Availability (ပြင်ပအလုပ်အကိုင်)",
            ttk.Combobox(scroll_frame, values=EXT_JOB_CHOICES, textvariable=self.var_ext_job, state="readonly"),
            row,
        )

        btn_row = ttk.Frame(form_box, padding=(0, 10, 0, 0))
        btn_row.pack(fill=X)

        ttk.Button(
            btn_row,
            text="+ စာရင်းထဲ ထည့်မည်",
            command=self._add_employee_to_queue,
            bootstyle=SUCCESS,
        ).pack(side=LEFT, padx=(0, 8))

        ttk.Button(
            btn_row,
            text="Clear Form",
            command=self._reset_form,
            bootstyle=SECONDARY,
        ).pack(side=LEFT)

        ttk.Button(
            btn_row,
            text="ခန့်မှန်းခြင်း Tab သို့ သွားမည် →",
            command=lambda: self.notebook.select(self.tab_predict),
            bootstyle=PRIMARY,
        ).pack(side=RIGHT)

    def _build_predict_tab(self, parent: ttk.Frame) -> None:
        model_bar = ttk.Labelframe(
            parent,
            text="ခန့်မှန်းရန် Model ရွေးချယ်ခြင်း (အများဆုံး Model ၂ ခု နှိုင်းယှဉ်နိုင်သည်)",
            padding=8,
        )
        model_bar.pack(fill=X, pady=(0, 8))

        ttk.Label(model_bar, text="Model 1:").pack(side=LEFT, padx=(0, 4))
        self.var_model_1 = tk.StringVar()
        self.cmb_model_1 = ttk.Combobox(
            model_bar,
            textvariable=self.var_model_1,
            state="readonly",
            width=26,
        )
        self.cmb_model_1.pack(side=LEFT, padx=(0, 4))
        self.cmb_model_1.bind("<<ComboboxSelected>>", lambda _e: self._on_model_slot_changed(1))

        ttk.Button(
            model_bar,
            text="Upload 1",
            command=lambda: self._browse_model_for_slot(1),
            bootstyle="info-outline",
        ).pack(side=LEFT, padx=(0, 14))

        ttk.Label(model_bar, text="Model 2 (Optional):").pack(side=LEFT, padx=(0, 4))
        self.var_model_2 = tk.StringVar(value="(None)")
        self.cmb_model_2 = ttk.Combobox(
            model_bar,
            textvariable=self.var_model_2,
            state="readonly",
            width=26,
        )
        self.cmb_model_2.pack(side=LEFT, padx=(0, 4))
        self.cmb_model_2.bind("<<ComboboxSelected>>", lambda _e: self._on_model_slot_changed(2))

        ttk.Button(
            model_bar,
            text="Upload 2",
            command=lambda: self._browse_model_for_slot(2),
            bootstyle="info-outline",
        ).pack(side=LEFT, padx=(0, 8))

        ttk.Button(
            model_bar,
            text="Refresh List",
            command=self._refresh_model_list,
            bootstyle="secondary-outline",
        ).pack(side=LEFT)

        v_paned = ttk.Panedwindow(parent, orient=VERTICAL)
        v_paned.pack(fill=BOTH, expand=YES)

        top_box = ttk.Frame(v_paned, padding=(0, 0, 0, 6))
        bottom_box = ttk.Frame(v_paned, padding=(0, 6, 0, 0))
        v_paned.add(top_box, weight=1)
        v_paned.add(bottom_box, weight=1)

        queue_box = ttk.Labelframe(top_box, text="ခန့်မှန်းရန် စောင့်ဆိုင်းနေသော ဝန်ထမ်းစာရင်း (Queue)", padding=8)
        queue_box.pack(fill=BOTH, expand=YES)

        q_cols = ("Emp_ID", "Age", "Department", "Rank", "Tenure_Years", "Yrs_Promo", "Other_Income_MMK")
        self.queue_tree = ttk.Treeview(queue_box, columns=q_cols, show="headings", height=6)
        for col in q_cols:
            self.queue_tree.heading(col, text=col)
            self.queue_tree.column(col, width=110, anchor=CENTER)
        self.queue_tree.column("Rank", width=190, anchor=W)
        self.queue_tree.pack(fill=BOTH, expand=YES)

        q_actions = ttk.Frame(queue_box, padding=(0, 6, 0, 0))
        q_actions.pack(fill=X)

        ttk.Button(
            q_actions,
            text="ရွေးထားသော ဝန်ထမ်းကို ဖယ်မည်",
            command=self._remove_selected_queued,
            bootstyle="danger-outline",
        ).pack(side=LEFT)

        ttk.Button(
            q_actions,
            text="စာရင်းအားလုံး ရှင်းမည်",
            command=self._clear_queue,
            bootstyle="warning-outline",
        ).pack(side=LEFT, padx=6)

        ttk.Button(
            q_actions,
            text="▶ ခန့်မှန်းချက် ထုတ်မည် (Predict)",
            command=self._run_prediction,
            bootstyle=PRIMARY,
        ).pack(side=RIGHT)

        res_box = ttk.Labelframe(bottom_box, text="ခန့်မှန်းချက် ရလဒ်များ (Prediction Results)", padding=8)
        res_box.pack(fill=BOTH, expand=YES)

        r_cols = (
            "Emp_ID",
            "Age",
            "Department",
            "Rank",
            "Salary_MMK",
            "M1_Leave_Pct",
            "M2_Leave_Pct",
            "Decision_Action",
            "Risk_Reasons",
        )
        self.res_tree = ttk.Treeview(res_box, columns=r_cols, show="headings", height=7)
        for col in r_cols:
            self.res_tree.heading(col, text=col)
            self.res_tree.column(col, width=105, anchor=CENTER)
        self.res_tree.column("Rank", width=160, anchor=W)
        self.res_tree.column("Decision_Action", width=310, anchor=W)
        self.res_tree.column("Risk_Reasons", width=270, anchor=W)
        self.res_tree.pack(fill=BOTH, expand=YES)

        r_actions = ttk.Frame(res_box, padding=(0, 6, 0, 0))
        r_actions.pack(fill=X)

        ttk.Button(
            r_actions,
            text="CSV ဖိုင်ထဲ သိမ်းဆည်းမည် (prediction_results.csv)",
            command=self._save_results_csv,
            bootstyle=SUCCESS,
        ).pack(side=LEFT)

        ttk.Button(
            r_actions,
            text="ရှိပြီးသား CSV ဖတ်ကြည့်မည်",
            command=self._load_existing_csv,
            bootstyle="info-outline",
        ).pack(side=LEFT, padx=6)

        ttk.Button(
            r_actions,
            text="Dashboard ကြည့်မည် →",
            command=lambda: self.notebook.select(self.tab_dashboard),
            bootstyle="secondary-outline",
        ).pack(side=RIGHT)

    def _build_dashboard_tab(self, parent: ttk.Frame) -> None:
        top_bar = ttk.Frame(parent)
        top_bar.pack(fill=X, pady=(0, 10))

        ttk.Label(
            top_bar,
            text="ခန့်မှန်းထားသော ဝန်ထမ်းများ၏ ထွက်နိုင်ခြေ Dashboard",
            font=(self.font_family, 13, "bold"),
        ).pack(side=LEFT)

        ttk.Button(
            top_bar,
            text="↻ Dashboard Refresh",
            command=self._refresh_dashboard,
            bootstyle="info-outline",
        ).pack(side=RIGHT)

        cards_frame = ttk.Frame(parent)
        cards_frame.pack(fill=X, pady=(0, 12))
        for i in range(5):
            cards_frame.columnconfigure(i, weight=1)

        def make_card(col: int, title: str, style_name: str) -> ttk.Label:
            box = ttk.Labelframe(cards_frame, text=title, padding=10)
            box.grid(row=0, column=col, sticky=EW, padx=4)
            lbl = ttk.Label(
                box,
                text="0",
                font=(self.font_family, 15, "bold"),
                bootstyle=style_name,
            )
            lbl.pack(anchor=CENTER)
            return lbl

        self.lbl_dash_total = make_card(0, "စုစုပေါင်း ဝန်ထမ်း", PRIMARY)
        self.lbl_dash_high = make_card(1, "High Risk (≥65%)", DANGER)
        self.lbl_dash_med = make_card(2, "Medium Risk (40-64%)", WARNING)
        self.lbl_dash_low = make_card(3, "Low Risk (<40%)", SUCCESS)
        self.lbl_dash_avg = make_card(4, "ပျမ်းမျှ Leave %", INFO)

        charts_frame = ttk.Frame(parent)
        charts_frame.pack(fill=BOTH, expand=YES)
        charts_frame.columnconfigure(0, weight=1)
        charts_frame.columnconfigure(1, weight=1)
        charts_frame.rowconfigure(0, weight=1)

        left_chart = ttk.Labelframe(charts_frame, text="Risk Tier ခွဲခြားမှု (Count)", padding=8)
        left_chart.grid(row=0, column=0, sticky=NSEW, padx=(0, 6))

        right_chart = ttk.Labelframe(charts_frame, text="ဝန်ထမ်းအလိုက် ထွက်နိုင်ခြေ (Leave Prob %)", padding=8)
        right_chart.grid(row=0, column=1, sticky=NSEW, padx=(6, 0))

        self.fig_risk, self.ax_risk = plt.subplots(figsize=(5.5, 4.2), dpi=100)
        self.canvas_risk = FigureCanvasTkAgg(self.fig_risk, master=left_chart)
        self.canvas_risk.get_tk_widget().pack(fill=BOTH, expand=YES)

        self.fig_emp, self.ax_emp = plt.subplots(figsize=(6.5, 4.2), dpi=100)
        self.canvas_emp = FigureCanvasTkAgg(self.fig_emp, master=right_chart)
        self.canvas_emp.get_tk_widget().pack(fill=BOTH, expand=YES)

    def _refresh_dashboard(self) -> None:
        df = self.last_scored_df
        if df is None or df.empty:
            self.lbl_dash_total.configure(text="0")
            self.lbl_dash_high.configure(text="0")
            self.lbl_dash_med.configure(text="0")
            self.lbl_dash_low.configure(text="0")
            self.lbl_dash_avg.configure(text="0.0%")

            self.ax_risk.clear()
            self.ax_risk.text(0.5, 0.5, "No Prediction Data Yet", ha="center", va="center")
            self.canvas_risk.draw()

            self.ax_emp.clear()
            self.ax_emp.text(0.5, 0.5, "Run Predict in Tab 2 First", ha="center", va="center")
            self.canvas_emp.draw()
            return

        prob_col = "Effective_Leave_Pct" if "Effective_Leave_Pct" in df.columns else "Leave_Prob_Pct"
        probs = pd.to_numeric(df[prob_col], errors="coerce").fillna(0.0)
        high_cnt = int((probs >= 65.0).sum())
        med_cnt = int(((probs >= 40.0) & (probs < 65.0)).sum())
        low_cnt = int((probs < 40.0).sum())
        total_cnt = len(df)
        avg_prob = float(probs.mean())

        self.lbl_dash_total.configure(text=f"{total_cnt} ဦး")
        self.lbl_dash_high.configure(text=f"{high_cnt} ဦး")
        self.lbl_dash_med.configure(text=f"{med_cnt} ဦး")
        self.lbl_dash_low.configure(text=f"{low_cnt} ဦး")
        self.lbl_dash_avg.configure(text=f"{avg_prob:.1f}%")

        self.ax_risk.clear()
        tiers = ["High Risk", "Medium Risk", "Low Risk"]
        counts = [high_cnt, med_cnt, low_cnt]
        colors = ["#d9534f", "#f0ad4e", "#5cb85c"]
        bars = self.ax_risk.bar(tiers, counts, color=colors, width=0.5)
        self.ax_risk.set_ylabel("Employees")
        self.ax_risk.set_ylim(0, max(counts + [1]) + 1)
        for bar, cnt in zip(bars, counts):
            self.ax_risk.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                str(cnt),
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        self.fig_risk.tight_layout()
        self.canvas_risk.draw()

        self.ax_emp.clear()
        sub_df = df.head(15).copy()
        emp_labels = sub_df["Emp_ID"].astype(str).tolist()
        emp_probs = pd.to_numeric(sub_df[prob_col], errors="coerce").fillna(0.0).tolist()
        bar_cols = [
            "#d9534f" if p >= 65.0 else ("#f0ad4e" if p >= 40.0 else "#5cb85c")
            for p in emp_probs
        ]
        y_pos = np.arange(len(emp_labels))
        hbars = self.ax_emp.barh(y_pos, emp_probs, color=bar_cols)
        self.ax_emp.set_yticks(y_pos)
        self.ax_emp.set_yticklabels(emp_labels)
        self.ax_emp.invert_yaxis()
        self.ax_emp.set_xlim(0, 108)
        self.ax_emp.set_xlabel("Leave Probability (%)")
        for bar, p in zip(hbars, emp_probs):
            self.ax_emp.text(
                bar.get_width() + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f"{p:.1f}%",
                va="center",
                fontsize=8,
            )
        self.fig_emp.tight_layout()
        self.canvas_emp.draw()

    def _build_train_tab(self, parent: ttk.Frame) -> None:
        train_card = ttk.Labelframe(
            parent,
            text="CSV ဖိုင် စစ်ဆေးခြင်း၊ Model လေ့ကျင့်ခြင်းနှင့် သိမ်းဆည်းခြင်း (.joblib)",
            padding=14,
        )
        train_card.pack(fill=X, pady=(0, 10))
        train_card.columnconfigure(1, weight=1)

        self.var_train_csv = tk.StringVar(value=str(BASE_DIR / "hr_attrition_150.csv"))
        self.var_train_dept = tk.StringVar(value="All")
        self.var_train_model_label = tk.StringVar(value=list(MODEL_TYPE_OPTIONS.keys())[0])
        self.var_out_model_name = tk.StringVar(value="attrition_model.joblib")
        self.var_set_active_after_train = tk.BooleanVar(value=True)

        ttk.Label(train_card, text="Training CSV ဖိုင်:").grid(row=0, column=0, sticky=W, pady=6, padx=(0, 10))
        csv_row = ttk.Frame(train_card)
        csv_row.grid(row=0, column=1, sticky=EW, pady=6)
        csv_row.columnconfigure(0, weight=1)
        ttk.Entry(csv_row, textvariable=self.var_train_csv).grid(row=0, column=0, sticky=EW, padx=(0, 8))
        ttk.Button(
            csv_row,
            text="CSV ရွေး / စစ်ဆေးရန်",
            command=self._browse_and_validate_train_csv,
            bootstyle="info-outline",
        ).grid(row=0, column=1)

        ttk.Label(train_card, text="Filter Department (ဌာနအလိုက်):").grid(
            row=1, column=0, sticky=W, pady=6, padx=(0, 10)
        )
        ttk.Combobox(
            train_card,
            values=["All"] + DEPARTMENTS,
            textvariable=self.var_train_dept,
            state="readonly",
            width=25,
        ).grid(row=1, column=1, sticky=W, pady=6)

        ttk.Label(train_card, text="Model အမျိုးအစား (Algorithm):").grid(
            row=2, column=0, sticky=W, pady=6, padx=(0, 10)
        )
        cmb_model_type = ttk.Combobox(
            train_card,
            values=list(MODEL_TYPE_OPTIONS.keys()),
            textvariable=self.var_train_model_label,
            state="readonly",
            width=28,
        )
        cmb_model_type.grid(row=2, column=1, sticky=W, pady=6)
        cmb_model_type.bind("<<ComboboxSelected>>", self._on_train_model_type_changed)

        ttk.Label(train_card, text="ထုတ်မည့် Model ဖိုင်အမည် (.joblib):").grid(
            row=3, column=0, sticky=W, pady=6, padx=(0, 10)
        )
        ttk.Entry(train_card, textvariable=self.var_out_model_name).grid(row=3, column=1, sticky=EW, pady=6)

        ttk.Checkbutton(
            train_card,
            text="Train ပြီးပါက Model 1 အဖြစ် တစ်ပါတည်း ရွေးချယ်ထားမည်",
            variable=self.var_set_active_after_train,
            bootstyle=SUCCESS,
        ).grid(row=4, column=1, sticky=W, pady=(6, 8))

        btn_train_row = ttk.Frame(train_card)
        btn_train_row.grid(row=5, column=1, sticky=W, pady=(4, 0))

        ttk.Button(
            btn_train_row,
            text="1. CSV Format စစ်ဆေးမည်",
            command=self._validate_current_train_csv,
            bootstyle="warning-outline",
        ).pack(side=LEFT, padx=(0, 8))

        self.btn_start_train = ttk.Button(
            btn_train_row,
            text="2. Model စတင် Train မည် (.joblib)",
            command=self._run_model_training,
            bootstyle=PRIMARY,
        )
        self.btn_start_train.pack(side=LEFT)

        log_card = ttk.Labelframe(parent, text="Schema Validation & Training Evaluation Log", padding=10)
        log_card.pack(fill=BOTH, expand=YES)

        self.txt_train_log = tk.Text(
            log_card,
            wrap=WORD,
            height=15,
            font=("Consolas", 10),
        )
        self.txt_train_log.pack(fill=BOTH, expand=YES)

    def _on_train_model_type_changed(self, _event=None) -> None:
        m_type = MODEL_TYPE_OPTIONS.get(self.var_train_model_label.get(), "rf")
        dept = self.var_train_dept.get()
        dept_suffix = "" if dept == "All" else f"_{dept.replace('&', '')}"
        if m_type == "rf" and dept == "All":
            self.var_out_model_name.set("attrition_model.joblib")
        else:
            self.var_out_model_name.set(f"model_{m_type}{dept_suffix}.joblib")

    def _append_train_log(self, text: str) -> None:
        self.txt_train_log.insert(END, text + "\n")
        self.txt_train_log.see(END)

    def _browse_and_validate_train_csv(self) -> None:
        file_path = filedialog.askopenfilename(
            initialdir=str(BASE_DIR),
            title="Training CSV ဖိုင် ရွေးချယ်ရန်",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not file_path:
            return
        self.var_train_csv.set(file_path)
        stem = Path(file_path).stem.lower()
        for dept in DEPARTMENTS:
            if dept.lower() in stem:
                self.var_train_dept.set(dept)
                self._on_train_model_type_changed()
                break
        self._validate_current_train_csv()

    def _validate_current_train_csv(self) -> bool:
        csv_path = Path(self.var_train_csv.get().strip())
        self.txt_train_log.delete("1.0", END)
        self.validated_train_df = None

        if not csv_path.exists():
            self._append_train_log(f"[INVALID] CSV ဖိုင် မတွေ့ပါ: {csv_path}")
            messagebox.showerror("CSV မတွေ့ပါ", f"CSV ဖိုင်ကို မတွေ့ရှိပါ:\n{csv_path}")
            return False

        self._append_train_log(f"Checking CSV format: {csv_path}")
        self._append_train_log("Required fields: " + ", ".join(REQUIRED_TRAIN_FIELDS))

        ok, valid_df, issues = validate_and_load_training_csv(csv_path, self.salary_scale)
        if not ok or valid_df is None:
            self._append_train_log("\n[FORMAT မကိုက်ညီပါ - အောက်ပါအတိုင်း ပြင်ဆင်ပြီးမှ Upload/Train လုပ်ပါ]")
            for idx, msg in enumerate(issues, start=1):
                self._append_train_log(f"  {idx}. {msg}")
            messagebox.showwarning(
                "CSV Format မကိုက်ညီသေးပါ",
                "သတ်မှတ်ထားသော field/data format နှင့် မကိုက်ညီပါ။\n"
                "လိုအပ်ချက်များကို Log ထဲတွင် ကြည့်ပြီး သတ်မှတ်ပုံစံအတိုင်း ပြန်ပြင်ပါ:\n\n"
                + "\n".join(f"- {m}" for m in issues),
            )
            return False

        self.validated_train_df = valid_df
        self._append_train_log(f"[VALID] CSV format ကိုက်ညီပါသည် ({len(valid_df)} rows)။ Model train နိုင်ပါပြီ။")
        return True

    def _run_model_training(self) -> None:
        if not self._validate_current_train_csv():
            return

        assert self.validated_train_df is not None
        out_name = self.var_out_model_name.get().strip() or "attrition_model.joblib"
        if not out_name.endswith(".joblib"):
            out_name += ".joblib"
        out_path = BASE_DIR / out_name

        try:
            selected_dept = self.var_train_dept.get()
            model_type = MODEL_TYPE_OPTIONS.get(self.var_train_model_label.get(), "rf")
            if selected_dept != "All":
                self._append_train_log(f"Filtering Department == '{selected_dept}'...")
            self._append_train_log(f"Training model_type == '{model_type}'...")

            summary = train_attrition_model(
                df=self.validated_train_df,
                output_model_path=out_path,
                department=selected_dept,
                model_type=model_type,
                salary_scale=self.salary_scale,
            )

            auc = summary.get("auc")
            report = summary.get("report", "")
            saved_path: Path = summary["model_path"]

            self._append_train_log(f"\nModel Type: {summary.get('model_type', model_type)}")
            if auc is not None:
                self._append_train_log(f"Test ROC-AUC: {auc:.3f}\n")
            else:
                self._append_train_log("\nTest ROC-AUC: N/A (single class in test split)\n")
            self._append_train_log(report)
            self._append_train_log(f"Saved model successfully -> {saved_path}")

            if self.var_set_active_after_train.get():
                self._load_model_into_slot(saved_path, slot=1, show_alert=False)
            else:
                self._refresh_model_list()

            auc_text = f"{auc:.3f}" if auc is not None else "N/A"
            messagebox.showinfo(
                "Model Train ပြီးပါပြီ",
                f"Model ({summary.get('model_type', model_type)}) ကို သိမ်းဆည်းပြီးပါပြီ:\n{saved_path}\n\nTest ROC-AUC: {auc_text}",
            )
        except Exception as exc:
            self._append_train_log(f"\n[ERROR] {exc}")
            messagebox.showerror("Train မအောင်မြင်ပါ", str(exc))

    def _update_next_emp_id(self) -> None:
        self.var_emp_id.set(f"EMP{151 + len(self.queued_records)}")

    def _refresh_salary_preview(self) -> None:
        if not self.salary_scale:
            return
        try:
            rank = self.var_rank.get()
            yrs_promo = float(self.var_yrs_promo.get() or 0)
            other_inc = int(self.var_other_inc.get() or 0)
            base_sal = compute_salary_mmk(rank, yrs_promo, salary_scale=self.salary_scale)
            allowance = DEFAULT_ALLOWANCE_MMK
            total_inc = base_sal + allowance + other_inc

            self.lbl_base_sal.configure(text=f"{base_sal:,} ကျပ်")
            self.lbl_allow.configure(text=f"{allowance:,} ကျပ်")
            self.lbl_total_inc.configure(text=f"{total_inc:,} ကျပ်")
        except Exception:
            pass

    def _append_record_to_queue(self, record: dict) -> None:
        self.queued_records.append(record)
        self.queue_tree.insert(
            "",
            END,
            values=(
                record["Emp_ID"],
                record["Age"],
                record["Department"],
                record["Rank"],
                record["Tenure_Years"],
                record["Years_Since_Promotion"],
                f"{int(record['Other_Income_MMK']):,}",
            ),
        )

    def _add_employee_to_queue(self) -> None:
        try:
            emp_id = self.var_emp_id.get().strip() or f"EMP{151 + len(self.queued_records)}"
            age = int(self.var_age.get())
            tenure = float(self.var_tenure.get())
            yrs_promo = float(self.var_yrs_promo.get())
            other_inc = int(self.var_other_inc.get())
            overtime = int(self.var_overtime.get())
            job_sat = int(self.var_job_sat.get())
            wlb = int(self.var_wlb.get())
            mgr_sup = int(self.var_mgr_sup.get())
            skill = int(self.var_skill.get())
            promo_opp = int(self.var_promo_opp.get())

            if not (18 <= age <= 65):
                raise ValueError("အသက် (Age) သည် 18 မှ 65 အတွင်း ဖြစ်ရပါမည်။")
            if tenure < 0 or yrs_promo < 0:
                raise ValueError("လုပ်သက် နှင့် ရာထူးတိုးပြီးနှစ် တို့သည် 0 ထက် မနည်းရပါ။")
            if not (1 <= job_sat <= 10 and 1 <= wlb <= 10 and 1 <= mgr_sup <= 10 and 1 <= promo_opp <= 10):
                raise ValueError("1-to-10 scale များသည် 1 မှ 10 အတွင်း ဖြစ်ရပါမည်။")
            if not (1 <= skill <= 5):
                raise ValueError("Skill_1to5 သည် 1 မှ 5 အတွင်း ဖြစ်ရပါမည်။")
        except ValueError as exc:
            messagebox.showerror("ထည့်သွင်းမှု မမှန်ကန်ပါ", str(exc))
            return

        record = {
            "Emp_ID": emp_id,
            "Age": age,
            "Department": self.var_dept.get(),
            "Rank": normalize_rank(self.var_rank.get()),
            "Tenure_Years": tenure,
            "Years_Since_Promotion": yrs_promo,
            "Other_Income_MMK": other_inc,
            "Overtime_Hours_Monthly": overtime,
            "Job_Satisfaction_1to10": job_sat,
            "WorkLife_Balance_1to10": wlb,
            "Manager_Support_1to10": mgr_sup,
            "Marital_Status": self.var_marital.get(),
            "Education_Status": self.var_edu.get(),
            "Skill_1to5": skill,
            "Promotion_Opportunity_1to10": promo_opp,
            "External_Job_Availability": self.var_ext_job.get(),
        }

        self._append_record_to_queue(record)
        self._update_next_emp_id()
        messagebox.showinfo("ထည့်သွင်းပြီးပါပြီ", f"{emp_id} ကို Queue စာရင်းထဲ ထည့်သွင်းပြီးပါပြီ။")

    def _browse_entry_csv(self) -> None:
        file_path = filedialog.askopenfilename(
            initialdir=str(BASE_DIR),
            title="ဝန်ထမ်း CSV ဖိုင် ရွေးချယ်ရန်",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if file_path:
            self.var_entry_csv.set(file_path)

    def _import_csv_to_queue(self) -> None:
        csv_path = Path(self.var_entry_csv.get().strip())
        if not csv_path.exists():
            messagebox.showerror("CSV မတွေ့ပါ", f"CSV ဖိုင်ကို မတွေ့ရှိပါ:\n{csv_path}")
            return

        try:
            df = pd.read_csv(csv_path)
            df.columns = [str(c).strip() for c in df.columns]
            req_predict_cols = [c for c in REQUIRED_TRAIN_FIELDS if c != "Attrition"]
            missing = [c for c in req_predict_cols if c not in df.columns]
            if missing:
                raise ValueError(f"လိုအပ်သော column များ လိုနေပါသည်: {missing}")

            added = 0
            for _, row in df.iterrows():
                emp_id = str(row.get("Emp_ID", "")).strip() or f"EMP{151 + len(self.queued_records)}"
                rec = {
                    "Emp_ID": emp_id,
                    "Age": int(row["Age"]),
                    "Department": str(row["Department"]).strip(),
                    "Rank": normalize_rank(str(row["Rank"])),
                    "Tenure_Years": float(row["Tenure_Years"]),
                    "Years_Since_Promotion": float(row["Years_Since_Promotion"]),
                    "Other_Income_MMK": int(float(row["Other_Income_MMK"])),
                    "Overtime_Hours_Monthly": int(float(row["Overtime_Hours_Monthly"])),
                    "Job_Satisfaction_1to10": int(float(row["Job_Satisfaction_1to10"])),
                    "WorkLife_Balance_1to10": int(float(row["WorkLife_Balance_1to10"])),
                    "Manager_Support_1to10": int(float(row["Manager_Support_1to10"])),
                    "Marital_Status": str(row["Marital_Status"]).strip(),
                    "Education_Status": str(row["Education_Status"]).strip(),
                    "Skill_1to5": int(float(row["Skill_1to5"])),
                    "Promotion_Opportunity_1to10": int(float(row["Promotion_Opportunity_1to10"])),
                    "External_Job_Availability": str(row["External_Job_Availability"]).strip(),
                }
                self._append_record_to_queue(rec)
                added += 1

            self._update_next_emp_id()
            messagebox.showinfo(
                "CSV ထည့်သွင်းပြီးပါပြီ",
                f"ဝန်ထမ်း {added} ဦးကို Queue စာရင်းထဲ ထည့်သွင်းပြီးပါပြီ။\n'၂။ ခန့်မှန်းခြင်း' Tab တွင် Predict လုပ်နိုင်ပါသည်။",
            )
        except Exception as exc:
            messagebox.showerror("CSV Import မအောင်မြင်ပါ", str(exc))

    def _remove_selected_queued(self) -> None:
        selected = self.queue_tree.selection()
        if not selected:
            return
        indices = sorted([self.queue_tree.index(item) for item in selected], reverse=True)
        for item in selected:
            self.queue_tree.delete(item)
        for idx in indices:
            if 0 <= idx < len(self.queued_records):
                self.queued_records.pop(idx)
        self._update_next_emp_id()

    def _clear_queue(self) -> None:
        for item in self.queue_tree.get_children():
            self.queue_tree.delete(item)
        self.queued_records.clear()
        self._update_next_emp_id()

    def _reset_form(self) -> None:
        self._update_next_emp_id()
        self.var_age.set(32)
        self.var_dept.set(DEPARTMENTS[0])
        ranks = list(self.salary_scale.keys())
        if ranks:
            self.var_rank.set(ranks[0])
        self.var_tenure.set(5.0)
        self.var_yrs_promo.set(2.0)
        self.var_other_inc.set(0)
        self.var_overtime.set(10)
        self.var_job_sat.set(7)
        self.var_wlb.set(7)
        self.var_mgr_sup.set(7)
        self.var_marital.set("Married")
        self.var_edu.set("Bachelor")
        self.var_skill.set(3)
        self.var_promo_opp.set(6)
        self.var_ext_job.set("Medium")
        self._refresh_salary_preview()

    def _get_selected_models_for_prediction(self) -> list[dict]:
        selected_names: list[str] = []
        for raw_name in [self.var_model_1.get().strip(), self.var_model_2.get().strip()]:
            if raw_name and raw_name != "(None)" and raw_name not in selected_names:
                selected_names.append(raw_name)

        if len(selected_names) > 2:
            selected_names = selected_names[:2]

        loaded_list: list[dict] = []
        for name in selected_names:
            path = self._resolve_model_path(name)
            if path and path.exists():
                loaded_list.append(self._load_artifact_from_path(path))
        return loaded_list

    def _run_prediction(self) -> None:
        models_to_use = self._get_selected_models_for_prediction()
        if not models_to_use:
            messagebox.showerror(
                "Model မရှိပါ",
                "အရင်ဆုံး Model 1 ကို ရွေးချယ်/Upload လုပ်ပါ သို့မဟုတ် '၄။ Train model' Tab မှ train ပါ။",
            )
            return
        if not self.queued_records:
            messagebox.showinfo("စာရင်းလွတ်နေပါသည်", "ခန့်မှန်းရန် ဝန်ထမ်းအချက်အလက် အရင်ထည့်သွင်းပါ။")
            return

        try:
            m1_art = models_to_use[0]
            m2_art = models_to_use[1] if len(models_to_use) > 1 else None

            scored_1 = enrich_compensation_features(
                pd.DataFrame(self.queued_records),
                salary_scale=m1_art["salary_scale"],
                allowance_mmk=DEFAULT_ALLOWANCE_MMK,
            )
            probs_1 = m1_art["pipeline"].predict_proba(scored_1[m1_art["feature_columns"]])[:, 1]
            pcts_1 = np.round(probs_1 * 100, 1)

            if m2_art is not None:
                scored_2 = enrich_compensation_features(
                    pd.DataFrame(self.queued_records),
                    salary_scale=m2_art["salary_scale"],
                    allowance_mmk=DEFAULT_ALLOWANCE_MMK,
                )
                probs_2 = m2_art["pipeline"].predict_proba(scored_2[m2_art["feature_columns"]])[:, 1]
                pcts_2 = np.round(probs_2 * 100, 1)
            else:
                pcts_2 = None

            imp_1 = _get_feature_importance_map(m1_art["pipeline"])
            imp_2 = _get_feature_importance_map(m2_art["pipeline"]) if m2_art is not None else {}

            m1_col_text = f"M1: {m1_art['name']} (%)"
            m2_col_text = f"M2: {m2_art['name']} (%)" if m2_art is not None else "M2: -"
            self.res_tree.heading("M1_Leave_Pct", text=m1_col_text)
            self.res_tree.heading("M2_Leave_Pct", text=m2_col_text)

            m1_disp: list[str] = []
            m2_disp: list[str] = []
            eff_pcts: list[float] = []
            actions: list[str] = []
            reasons_list: list[str] = []

            for idx, (_, row) in enumerate(scored_1.iterrows()):
                p1 = float(pcts_1[idx])
                m1_disp.append(f"{p1:.1f}%")

                if pcts_2 is not None and m2_art is not None:
                    p2 = float(pcts_2[idx])
                    m2_disp.append(f"{p2:.1f}%")
                    eff_p, act_str = build_decision_action(p1, p2, m1_art["name"], m2_art["name"])
                    chosen_imp = imp_1 if p1 >= p2 else imp_2
                else:
                    m2_disp.append("-")
                    eff_p, act_str = build_decision_action(p1, None, m1_art["name"], None)
                    chosen_imp = imp_1

                eff_pcts.append(eff_p)
                actions.append(act_str)
                reasons_list.append(explain_attrition_reasons(row, eff_p, chosen_imp))

            result_df = pd.DataFrame({
                "Emp_ID": scored_1["Emp_ID"],
                "Age": scored_1["Age"],
                "Department": scored_1["Department"],
                "Rank": scored_1["Rank"],
                "Salary_MMK": scored_1["Monthly_Salary_MMK"],
                "M1_Leave_Pct": m1_disp,
                "M2_Leave_Pct": m2_disp,
                "Effective_Leave_Pct": eff_pcts,
                "Decision_Action": actions,
                "Risk_Reasons": reasons_list,
            })

            self.last_scored_df = result_df
            self._populate_results_tree(result_df)
            self._refresh_dashboard()
        except Exception as exc:
            messagebox.showerror("ခန့်မှန်းချက် ထုတ်မရပါ", str(exc))

    def _populate_results_tree(self, df: pd.DataFrame) -> None:
        for item in self.res_tree.get_children():
            self.res_tree.delete(item)

        for _, row in df.iterrows():
            self.res_tree.insert(
                "",
                END,
                values=(
                    row.get("Emp_ID", ""),
                    row.get("Age", ""),
                    row.get("Department", ""),
                    row.get("Rank", ""),
                    f"{int(row.get('Salary_MMK', 0)):,}",
                    row.get("M1_Leave_Pct", ""),
                    row.get("M2_Leave_Pct", "-"),
                    row.get("Decision_Action", ""),
                    row.get("Risk_Reasons", ""),
                ),
            )

    def _save_results_csv(self) -> None:
        if self.last_scored_df.empty:
            messagebox.showinfo("ရလဒ် မရှိသေးပါ", "အရင်ဆုံး ခန့်မှန်းချက် ထုတ်ပေးပါ။")
            return

        if RESULTS_CSV_PATH.exists():
            existing_df = pd.read_csv(RESULTS_CSV_PATH)
            combined_df = pd.concat([existing_df, self.last_scored_df], ignore_index=True)
            combined_df = combined_df.drop_duplicates(subset=["Emp_ID"], keep="last")
        else:
            combined_df = self.last_scored_df.copy()

        combined_df.to_csv(RESULTS_CSV_PATH, index=False, encoding="utf-8-sig")
        messagebox.showinfo("သိမ်းဆည်းပြီးပါပြီ", f"CSV ဖိုင်ထဲ သိမ်းဆည်းပြီးပါပြီ:\n{RESULTS_CSV_PATH}")

    def _load_existing_csv(self) -> None:
        csv_file = filedialog.askopenfilename(
            initialdir=str(BASE_DIR),
            title="prediction_results.csv ရွေးချယ်ရန်",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not csv_file:
            return
        df = pd.read_csv(csv_file)
        if "M1_Leave_Pct" not in df.columns and "Leave_Prob_Pct" in df.columns:
            df["M1_Leave_Pct"] = df["Leave_Prob_Pct"].astype(str) + "%"
        if "M2_Leave_Pct" not in df.columns:
            df["M2_Leave_Pct"] = "-"
        if "Risk_Reasons" not in df.columns:
            df["Risk_Reasons"] = ""
        self.last_scored_df = df
        self._populate_results_tree(df)
        self._refresh_dashboard()


def main() -> None:
    app_window = ttk.Window(themename="cosmo")
    AttritionDesktopApp(app_window)
    app_window.mainloop()


if __name__ == "__main__":
    main()

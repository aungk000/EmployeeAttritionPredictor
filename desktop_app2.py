from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import ttkbootstrap as ttk
from ttkbootstrap.constants import *


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "attrition_model.joblib"
RESULTS_CSV_PATH = BASE_DIR / "prediction_results.csv"

EXPECTED_COLUMNS = [
    "Emp_ID",
    "Age",
    "Department",
    "Rank",
    "Tenure_Years",
    "Years_Since_Promotion",
    "Monthly_Salary_MMK",
    "Allowance_MMK",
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

DEFAULT_SALARY_SCALE = {
    "ညွှန်ကြားရေးမှူးချုပ်": (550000, 0, 550000, 0, True),
    "ဒုတိယညွှန်ကြားရေးမှူးချုပ်": (418000, 4000, 438000, 5, True),
    "ညွှန်ကြားရေးမှူး": (374000, 4000, 394000, 5, True),
    "ကျောင်းအုပ်ကြီး": (374000, 4000, 394000, 5, True),
    "ဒုတိယညွှန်ကြားရေးမှူး": (341000, 4000, 361000, 5, True),
    "ဒု-ကျောင်းအုပ်ကြီး": (341000, 4000, 361000, 5, True),
    "လ/ထ ညွှန်ကြားရေးမှူး": (308000, 4000, 328000, 5, True),
    "ဦးစီးအရာရှိ": (275000, 4000, 295000, 5, True),
    "ဦးစီးမှူး/ ရုံးအုပ်": (246000, 2000, 256000, 5, False),
    "စာရင်းကိုင် (၁)": (246000, 2000, 256000, 5, False),
    "စာရင်းစစ် (၁)": (246000, 2000, 256000, 5, False),
    "ငွေကိုင် (၁)": (246000, 2000, 256000, 5, False),
    "နည်းပြ": (216000, 2000, 226000, 5, False),
    "ဒု-ဦးစီးမှူး": (216000, 2000, 226000, 5, False),
}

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

RANK_ALIASES = {
    "ဦးစီးအရာူး/ ရုံးအုပ်": "ဦးစီးမှူး/ ရုံးအုပ်",
    "ဦးစီးမှူး/ရုံးအုပ်": "ဦးစီးမှူး/ ရုံးအုပ်",
}


def normalize_rank(rank: str) -> str:
    cleaned = str(rank).strip()
    return RANK_ALIASES.get(cleaned, cleaned)


def load_hr_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    if "Rank" not in df.columns and len(df.columns) == len(EXPECTED_COLUMNS):
        df = pd.read_csv(csv_path, header=None, names=EXPECTED_COLUMNS)

    if "Rank" not in df.columns:
        raise KeyError(
            f"'Rank' column not found in {csv_path}. Found columns: {list(df.columns)}"
        )
    return df


def compute_salary_mmk(salary_scale: dict, rank: str, years_since_promotion: float) -> int:
    norm_rank = normalize_rank(rank)
    if norm_rank not in salary_scale:
        raise ValueError(f"Unknown rank in salary_scale: '{rank}'")
    base, step, max_sal, max_inc, _ = salary_scale[norm_rank]
    increments = min(max_inc, max(0, int(years_since_promotion) // 2))
    return int(min(max_sal, base + increments * step))


def decision_tier(leave_pct: float) -> str:
    if leave_pct >= 65.0:
        return "High Risk - ကြိုတင်ဆွေးနွေး/ထိန်းသိမ်းရန်"
    if leave_pct >= 40.0:
        return "Medium Risk - စောင့်ကြည့်/အခွင့်အလမ်းညှိနှိုင်းရန်"
    return "Low Risk - ပုံမှန်ဆက်လက်စောင့်ကြည့်ရန်"


class AttritionDesktopApp:
    def __init__(self, root: ttk.Window) -> None:
        self.root = root
        self.root.title("ဝန်ထမ်းထွက်နှုန်း ခန့်မှန်းရေးစနစ် (Employee Attrition Predictor)")
        self.root.geometry("1340x860")
        self.root.minsize(1140, 740)

        self.font_family = self._detect_font()
        self._configure_fonts()

        self.model = None
        self.feature_columns: list[str] = []
        self.salary_scale: dict = dict(DEFAULT_SALARY_SCALE)
        self.active_model_path: Path | None = None

        self.queued_records: list[dict] = []
        self.last_scored_df: pd.DataFrame = pd.DataFrame()

        self._build_ui()
        self._refresh_model_list()

        initial_model = DEFAULT_MODEL_PATH if DEFAULT_MODEL_PATH.exists() else self._find_first_joblib()
        if initial_model:
            self._load_model_file(initial_model, show_alert=False)
        else:
            self.root.after(
                200,
                lambda: messagebox.showwarning(
                    "Model ဖိုင် မတွေ့ပါ",
                    "လက်ရှိ folder ထဲတွင် .joblib model ဖိုင် မတွေ့သေးပါ။\n"
                    "'Model လေ့ကျင့်ခြင်း (Train Model)' tab မှ CSV ဖြင့် model ထုတ်ယူနိုင်ပါသည်။",
                ),
            )

        self._refresh_salary_preview()
        self._update_next_emp_id()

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
        if hasattr(self, "cmb_model_select"):
            self.cmb_model_select["values"] = names
            if self.active_model_path and self.active_model_path.name in names:
                self.var_selected_model.set(self.active_model_path.name)
            elif names and not self.var_selected_model.get():
                self.var_selected_model.set(names[0])
        return names

    def _load_model_file(self, model_path: Path, show_alert: bool = True) -> bool:
        try:
            artifact = joblib.load(model_path)
            if not isinstance(artifact, dict) or "pipeline" not in artifact:
                raise ValueError("Invalid model artifact format.")
            self.model = artifact["pipeline"]
            self.feature_columns = list(artifact.get("feature_columns", []))
            self.salary_scale = dict(artifact.get("salary_scale", DEFAULT_SALARY_SCALE))
            self.active_model_path = model_path

            ranks = list(self.salary_scale.keys())
            if hasattr(self, "cmb_rank"):
                current_rank = self.var_rank.get()
                self.cmb_rank["values"] = ranks
                if current_rank not in ranks and ranks:
                    self.var_rank.set(ranks[0])

            self.var_selected_model.set(model_path.name)
            self.lbl_model_status.configure(
                text=f"Active Model: {model_path.name}",
                bootstyle=SUCCESS,
            )
            self._refresh_salary_preview()
            if show_alert:
                messagebox.showinfo("Model ရွေးချယ်ပြီးပါပြီ", f"အသုံးပြုမည့် Model:\n{model_path}")
            return True
        except Exception as exc:
            self.lbl_model_status.configure(text="Model Load Error", bootstyle=DANGER)
            if show_alert:
                messagebox.showerror("Model ဖတ်မရပါ", f"{model_path.name} ကို ဖတ်၍ မရပါ:\n{exc}")
            return False

    def _on_model_dropdown_selected(self, _event=None) -> None:
        chosen = self.var_selected_model.get().strip()
        if not chosen:
            return
        candidate = BASE_DIR / chosen
        if candidate.exists():
            self._load_model_file(candidate, show_alert=False)

    def _browse_model_file(self) -> None:
        file_path = filedialog.askopenfilename(
            initialdir=str(BASE_DIR),
            title="Joblib Model ဖိုင် ရွေးချယ်ရန်",
            filetypes=[("Joblib Model files", "*.joblib"), ("All files", "*.*")],
        )
        if file_path:
            self._load_model_file(Path(file_path), show_alert=True)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill=BOTH, expand=YES)

        # Header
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

        # Notebook Tabs
        self.notebook = ttk.Notebook(outer)
        self.notebook.pack(fill=BOTH, expand=YES)

        self.tab_predict = ttk.Frame(self.notebook, padding=10)
        self.tab_train = ttk.Frame(self.notebook, padding=14)

        self.notebook.add(self.tab_predict, text="  ဝန်ထမ်း ခန့်မှန်းခြင်း (Predict)  ")
        self.notebook.add(self.tab_train, text="  Model လေ့ကျင့်ခြင်း (Train Model)  ")

        self._build_predict_tab(self.tab_predict)
        self._build_train_tab(self.tab_train)

    def _build_predict_tab(self, parent: ttk.Frame) -> None:
        # Top Model Selection Bar
        model_bar = ttk.Labelframe(parent, text="အသုံးပြုမည့် Model ရွေးချယ်ရန် (ဌာနအလိုက် Model များ)", padding=8)
        model_bar.pack(fill=X, pady=(0, 8))

        ttk.Label(model_bar, text="Model ဖိုင်:").pack(side=LEFT, padx=(0, 6))
        self.var_selected_model = tk.StringVar()
        self.cmb_model_select = ttk.Combobox(
            model_bar,
            textvariable=self.var_selected_model,
            state="readonly",
            width=36,
        )
        self.cmb_model_select.pack(side=LEFT, padx=(0, 6))
        self.cmb_model_select.bind("<<ComboboxSelected>>", self._on_model_dropdown_selected)

        ttk.Button(
            model_bar,
            text="Refresh List",
            command=self._refresh_model_list,
            bootstyle="secondary-outline",
        ).pack(side=LEFT, padx=(0, 6))

        ttk.Button(
            model_bar,
            text="အခြား Folder မှ .joblib ရွေးမည်",
            command=self._browse_model_file,
            bootstyle="info-outline",
        ).pack(side=LEFT)

        # Main split: Left = Form, Right = Top/Bottom Split (Queue & Results)
        paned = ttk.Panedwindow(parent, orient=HORIZONTAL)
        paned.pack(fill=BOTH, expand=YES)

        left_panel = ttk.Frame(paned, padding=(0, 0, 8, 0))
        right_panel = ttk.Frame(paned, padding=(8, 0, 0, 0))
        paned.add(left_panel, weight=4)
        paned.add(right_panel, weight=6)

        self._build_input_form(left_panel)
        self._build_results_area(right_panel)

    def _build_input_form(self, parent: ttk.Frame) -> None:
        form_box = ttk.Labelframe(parent, text="ဝန်ထမ်း အချက်အလက် ထည့်သွင်းရန်", padding=10)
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

        # Mouse wheel support
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind_all("<MouseWheel>", _on_mousewheel)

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
        self.lbl_allow = ttk.Label(scroll_frame, text="90,000 ကျပ်", font=(self.font_family, 10, "bold"))
        self.lbl_total_inc = ttk.Label(
            scroll_frame,
            text="90,000 ကျပ်",
            font=(self.font_family, 10, "bold"),
            bootstyle=INFO,
        )

        scroll_frame.columnconfigure(0, weight=0, minsize=210)
        scroll_frame.columnconfigure(1, weight=1, minsize=180)

        row = 0

        def add_row(label_txt: str, widget: tk.Widget, r: int) -> None:
            ttk.Label(scroll_frame, text=label_txt).grid(
                row=r, column=0, sticky=W, pady=4, padx=(0, 8)
            )
            widget.grid(row=r, column=1, sticky=EW, pady=4, padx=(0, 4))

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
        sal_card.grid(row=row, column=0, columnspan=2, sticky=EW, pady=6, padx=(0, 4))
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
        ).pack(side=LEFT, fill=X, expand=YES, padx=(0, 5))

        ttk.Button(
            btn_row,
            text="Clear Form",
            command=self._reset_form,
            bootstyle=SECONDARY,
        ).pack(side=RIGHT, padx=(5, 0))

    def _build_results_area(self, parent: ttk.Frame) -> None:
        # Top & Bottom split inside right panel
        v_paned = ttk.Panedwindow(parent, orient=VERTICAL)
        v_paned.pack(fill=BOTH, expand=YES)

        top_box = ttk.Frame(v_paned, padding=(0, 0, 0, 6))
        bottom_box = ttk.Frame(v_paned, padding=(0, 6, 0, 0))
        v_paned.add(top_box, weight=1)
        v_paned.add(bottom_box, weight=1)

        # Top: Queued Employees
        queue_box = ttk.Labelframe(top_box, text="ခန့်မှန်းရန် စောင့်ဆိုင်းနေသော ဝန်ထမ်းစာရင်း (Queue)", padding=8)
        queue_box.pack(fill=BOTH, expand=YES)

        q_cols = ("Emp_ID", "Age", "Department", "Rank", "Tenure_Years", "Yrs_Promo", "Other_Income_MMK")
        self.queue_tree = ttk.Treeview(queue_box, columns=q_cols, show="headings", height=5)
        for col in q_cols:
            self.queue_tree.heading(col, text=col)
            self.queue_tree.column(col, width=105, anchor=CENTER)
        self.queue_tree.column("Rank", width=180, anchor=W)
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

        # Bottom: Prediction Results
        res_box = ttk.Labelframe(bottom_box, text="ခန့်မှန်းချက် ရလဒ်များ (Prediction Results)", padding=8)
        res_box.pack(fill=BOTH, expand=YES)

        r_cols = (
            "Emp_ID",
            "Age",
            "Rank",
            "Salary_MMK",
            "Other_Inc_MMK",
            "Leave_Prob_Pct",
            "Stay_Prob_Pct",
            "Decision_Action",
        )
        self.res_tree = ttk.Treeview(res_box, columns=r_cols, show="headings", height=7)
        for col in r_cols:
            self.res_tree.heading(col, text=col)
            self.res_tree.column(col, width=105, anchor=CENTER)
        self.res_tree.column("Rank", width=170, anchor=W)
        self.res_tree.column("Decision_Action", width=260, anchor=W)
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

    def _build_train_tab(self, parent: ttk.Frame) -> None:
        train_card = ttk.Labelframe(
            parent,
            text="CSV ဖိုင်ဖြင့် Model လေ့ကျင့်ခြင်းနှင့် သိမ်းဆည်းခြင်း (.joblib)",
            padding=16,
        )
        train_card.pack(fill=X, pady=(0, 12))
        train_card.columnconfigure(1, weight=1)

        self.var_train_csv = tk.StringVar(value=str(BASE_DIR / "hr_attrition_150.csv"))
        self.var_train_dept = tk.StringVar(value="All")
        self.var_out_model_name = tk.StringVar(value="attrition_model.joblib")
        self.var_set_active_after_train = tk.BooleanVar(value=True)

        ttk.Label(train_card, text="Training CSV ဖိုင်:").grid(row=0, column=0, sticky=W, pady=6, padx=(0, 10))
        csv_row = ttk.Frame(train_card)
        csv_row.grid(row=0, column=1, sticky=EW, pady=6)
        csv_row.columnconfigure(0, weight=1)
        ttk.Entry(csv_row, textvariable=self.var_train_csv).grid(row=0, column=0, sticky=EW, padx=(0, 8))
        ttk.Button(
            csv_row,
            text="CSV ရွေးရန်",
            command=self._browse_train_csv,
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

        ttk.Label(train_card, text="ထုတ်မည့် Model ဖိုင်အမည် (.joblib):").grid(
            row=2, column=0, sticky=W, pady=6, padx=(0, 10)
        )
        ttk.Entry(train_card, textvariable=self.var_out_model_name).grid(row=2, column=1, sticky=EW, pady=6)

        ttk.Checkbutton(
            train_card,
            text="Train ပြီးပါက ခန့်မှန်းရန် Model အဖြစ် တစ်ပါတည်း ရွေးချယ်ထားမည်",
            variable=self.var_set_active_after_train,
            bootstyle=SUCCESS,
        ).grid(row=3, column=1, sticky=W, pady=(6, 10))

        ttk.Button(
            train_card,
            text="⚙ Model စတင် Train မည် (Train & Save .joblib)",
            command=self._run_model_training,
            bootstyle=PRIMARY,
        ).grid(row=4, column=1, sticky=W, pady=(4, 0))

        log_card = ttk.Labelframe(parent, text="Training Evaluation & Log", padding=12)
        log_card.pack(fill=BOTH, expand=YES)

        self.txt_train_log = tk.Text(
            log_card,
            wrap=WORD,
            height=16,
            font=("Consolas", 10),
        )
        self.txt_train_log.pack(fill=BOTH, expand=YES)

    def _browse_train_csv(self) -> None:
        file_path = filedialog.askopenfilename(
            initialdir=str(BASE_DIR),
            title="Training CSV ဖိုင် ရွေးချယ်ရန်",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if file_path:
            self.var_train_csv.set(file_path)
            stem = Path(file_path).stem.lower()
            for dept in DEPARTMENTS:
                if dept.lower() in stem:
                    self.var_train_dept.set(dept)
                    self.var_out_model_name.set(f"model_{dept.replace('&', '')}.joblib")
                    break

    def _append_train_log(self, text: str) -> None:
        self.txt_train_log.insert(END, text + "\n")
        self.txt_train_log.see(END)

    def _run_model_training(self) -> None:
        csv_path = Path(self.var_train_csv.get().strip())
        if not csv_path.exists():
            messagebox.showerror("CSV မတွေ့ပါ", f"CSV ဖိုင်ကို မတွေ့ရှိပါ:\n{csv_path}")
            return

        out_name = self.var_out_model_name.get().strip() or "attrition_model.joblib"
        if not out_name.endswith(".joblib"):
            out_name += ".joblib"
        out_path = BASE_DIR / out_name

        self.txt_train_log.delete("1.0", END)
        self._append_train_log(f"Loading CSV: {csv_path}")

        try:
            df = load_hr_csv(csv_path)
            df["Rank"] = df["Rank"].map(normalize_rank)

            selected_dept = self.var_train_dept.get()
            if selected_dept != "All":
                df = df[df["Department"].astype(str).str.strip() == selected_dept].copy()
                self._append_train_log(f"Filtered Department == '{selected_dept}' -> {len(df)} rows")

            if len(df) < 10:
                raise ValueError(f"Training data နည်းလွန်းပါသည် ({len(df)} rows)။ အနည်းဆုံး 10 rows လိုအပ်ပါသည်။")

            if "Attrition" not in df.columns:
                raise KeyError("'Attrition' column is missing in training CSV.")

            target = (df["Attrition"].astype(str).str.strip() == "Yes").astype(int)
            if target.nunique() < 2:
                raise ValueError("Selected data တွင် Attrition ('Yes' နှင့် 'No') နှစ်မျိုးလုံး ပါဝင်ရပါမည်။")

            salary_scale = dict(DEFAULT_SALARY_SCALE)
            df["Allowance_MMK"] = 90000
            df["Monthly_Salary_MMK"] = [
                compute_salary_mmk(salary_scale, r, y)
                for r, y in zip(df["Rank"], df["Years_Since_Promotion"])
            ]
            if "Other_Income_MMK" not in df.columns:
                df["Other_Income_MMK"] = 0
            df["Total_Income_MMK"] = (
                df["Monthly_Salary_MMK"] + df["Allowance_MMK"] + df["Other_Income_MMK"]
            )

            drop_cols = [c for c in ["Emp_ID", "Attrition"] if c in df.columns]
            X = df.drop(columns=drop_cols)

            cat_cols = [
                c
                for c in [
                    "Department",
                    "Rank",
                    "Marital_Status",
                    "Education_Status",
                    "External_Job_Availability",
                ]
                if c in X.columns
            ]
            num_cols = [c for c in X.columns if c not in cat_cols]

            preprocessor = ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                ("num", "passthrough", num_cols),
            ])

            pipeline = Pipeline([
                ("prep", preprocessor),
                ("clf", RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=42)),
            ])

            X_train, X_test, y_train, y_test = train_test_split(
                X, target, test_size=0.25, stratify=target, random_state=42
            )
            pipeline.fit(X_train, y_train)

            test_probs = pipeline.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, test_probs)
            report = classification_report(y_test, (test_probs >= 0.5).astype(int))

            artifact = {
                "pipeline": pipeline,
                "feature_columns": list(X.columns),
                "salary_scale": salary_scale,
            }
            joblib.dump(artifact, out_path)

            self._append_train_log(f"Test ROC-AUC: {auc:.3f}\n")
            self._append_train_log(report)
            self._append_train_log(f"Saved model successfully -> {out_path}")

            self._refresh_model_list()
            if self.var_set_active_after_train.get():
                self._load_model_file(out_path, show_alert=False)

            messagebox.showinfo(
                "Model Train ပြီးပါပြီ",
                f"Model ကို အောင်မြင်စွာ သိမ်းဆည်းပြီးပါပြီ:\n{out_path}\n\nTest ROC-AUC: {auc:.3f}",
            )
        except Exception as exc:
            self._append_train_log(f"[ERROR] {exc}")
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
            base_sal = compute_salary_mmk(self.salary_scale, rank, yrs_promo)
            allowance = 90000
            total_inc = base_sal + allowance + other_inc

            self.lbl_base_sal.configure(text=f"{base_sal:,} ကျပ်")
            self.lbl_allow.configure(text=f"{allowance:,} ကျပ်")
            self.lbl_total_inc.configure(text=f"{total_inc:,} ကျပ်")
        except Exception:
            pass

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
                f"{record['Other_Income_MMK']:,}",
            ),
        )
        self._update_next_emp_id()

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

    def _run_prediction(self) -> None:
        if not self.model:
            messagebox.showerror(
                "Model မရှိပါ",
                "အရင်ဆုံး Model တစ်ခု ရွေးချယ်ပါ သို့မဟုတ် 'Model လေ့ကျင့်ခြင်း' tab မှ train ပါ။",
            )
            return
        if not self.queued_records:
            messagebox.showinfo("စာရင်းလွတ်နေပါသည်", "ခန့်မှန်းရန် ဝန်ထမ်းအချက်အလက် အရင်ထည့်သွင်းပါ။")
            return

        try:
            scored = pd.DataFrame(self.queued_records).copy()
            scored["Allowance_MMK"] = 90000
            scored["Monthly_Salary_MMK"] = [
                compute_salary_mmk(self.salary_scale, r, y)
                for r, y in zip(scored["Rank"], scored["Years_Since_Promotion"])
            ]
            scored["Total_Income_MMK"] = (
                scored["Monthly_Salary_MMK"] + scored["Allowance_MMK"] + scored["Other_Income_MMK"]
            )

            probs_leave = self.model.predict_proba(scored[self.feature_columns])[:, 1]
            probs_stay = 1.0 - probs_leave

            result_df = pd.DataFrame({
                "Emp_ID": scored["Emp_ID"],
                "Age": scored["Age"],
                "Department": scored["Department"],
                "Rank": scored["Rank"],
                "Model_Used": self.active_model_path.name if self.active_model_path else "",
                "Salary_MMK": scored["Monthly_Salary_MMK"],
                "Other_Inc_MMK": scored["Other_Income_MMK"],
                "Leave_Prob_Pct": np.round(probs_leave * 100, 1),
                "Stay_Prob_Pct": np.round(probs_stay * 100, 1),
            })
            result_df["Decision_Action"] = [decision_tier(p) for p in result_df["Leave_Prob_Pct"]]

            self.last_scored_df = result_df
            self._populate_results_tree(result_df)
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
                    row.get("Rank", ""),
                    f"{int(row.get('Salary_MMK', 0)):,}",
                    f"{int(row.get('Other_Inc_MMK', 0)):,}",
                    f"{row.get('Leave_Prob_Pct', 0)}%",
                    f"{row.get('Stay_Prob_Pct', 0)}%",
                    row.get("Decision_Action", ""),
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
        self.last_scored_df = df
        self._populate_results_tree(df)


def main() -> None:
    app_window = ttk.Window(themename="cosmo")
    AttritionDesktopApp(app_window)
    app_window.mainloop()


if __name__ == "__main__":
    main()
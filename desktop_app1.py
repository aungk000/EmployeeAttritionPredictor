from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import joblib
import numpy as np
import pandas as pd
import ttkbootstrap as ttk
from ttkbootstrap.constants import *


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "attrition_model.joblib"
RESULTS_CSV_PATH = BASE_DIR / "prediction_results.csv"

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
        self.root.geometry("1280x820")
        self.root.minsize(1100, 720)

        self.font_family = self._detect_font()
        self._configure_fonts()

        self.artifact = self._load_model_artifact()
        self.model = self.artifact["pipeline"] if self.artifact else None
        self.feature_columns = self.artifact["feature_columns"] if self.artifact else []
        self.salary_scale = self.artifact["salary_scale"] if self.artifact else {}
        self.rank_list = list(self.salary_scale.keys()) if self.salary_scale else [
            "ညွှန်ကြားရေးမှူးချုပ်",
            "ဒုတိယညွှန်ကြားရေးမှူးချုပ်",
            "ညွှန်ကြားရေးမှူး",
            "ကျောင်းအုပ်ကြီး",
            "ဒုတိယညွှန်ကြားရေးမှူး",
            "ဒု-ကျောင်းအုပ်ကြီး",
            "လ/ထ ညွှန်ကြားရေးမှူး",
            "ဦးစီးအရာရှိ",
            "ဦးစီးမှူး/ ရုံးအုပ်",
            "စာရင်းကိုင် (၁)",
            "စာရင်းစစ် (၁)",
            "ငွေကိုင် (၁)",
            "နည်းပြ",
            "ဒု-ဦးစီးမှူး",
        ]

        self.queued_records: list[dict] = []
        self.last_scored_df: pd.DataFrame = pd.DataFrame()

        self._build_ui()
        self._refresh_salary_preview()
        self._update_next_emp_id()

        if not self.artifact:
            self.root.after(
                200,
                lambda: messagebox.showwarning(
                    "Model ဖိုင် မတွေ့ပါ",
                    f"Model ဖိုင်ကို မတွေ့ရှိပါ:\n{MODEL_PATH}\n\n"
                    "အရင်ဆုံး 'python train.py' ကို run ပြီး model ကို ထုတ်သိမ်းပေးပါ။",
                ),
            )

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
        style.configure("Treeview", font=(self.font_family, 9), rowheight=28)
        style.configure("Treeview.Heading", font=(self.font_family, 9, "bold"))

    def _load_model_artifact(self) -> dict | None:
        if not MODEL_PATH.exists():
            return None
        return joblib.load(MODEL_PATH)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill=BOTH, expand=YES)

        # Header
        header = ttk.Frame(outer)
        header.pack(fill=X, pady=(0, 10))

        ttk.Label(
            header,
            text="ဝန်ထမ်းထွက်နှုန်း ခန့်မှန်းခြင်းနှင့် ထိန်းသိမ်းမှု အကြံပြုစနစ်",
            font=(self.font_family, 16, "bold"),
            bootstyle=PRIMARY,
        ).pack(side=LEFT)

        status_text = (
            f"Model Loaded: {MODEL_PATH.name}"
            if self.artifact
            else "Model Missing (run train.py)"
        )
        status_style = SUCCESS if self.artifact else DANGER
        ttk.Label(
            header,
            text=status_text,
            font=(self.font_family, 9, "bold"),
            bootstyle=status_style,
        ).pack(side=RIGHT, padx=(8, 0))

        # Main split: Left = Form, Right = Queue + Results
        paned = ttk.Panedwindow(outer, orient=HORIZONTAL)
        paned.pack(fill=BOTH, expand=YES)

        left_panel = ttk.Frame(paned, padding=(0, 0, 10, 0))
        right_panel = ttk.Frame(paned, padding=(10, 0, 0, 0))
        paned.add(left_panel, weight=4)
        paned.add(right_panel, weight=6)

        self._build_input_form(left_panel)
        self._build_results_area(right_panel)

    def _build_input_form(self, parent: ttk.Frame) -> None:
        form_box = ttk.Labelframe(parent, text="ဝန်ထမ်း အချက်အလက် ထည့်သွင်းရန်", padding=12)
        form_box.pack(fill=BOTH, expand=YES)

        canvas = tk.Canvas(form_box, highlightthickness=0)
        scrollbar = ttk.Scrollbar(form_box, orient=VERTICAL, command=canvas.yview)
        scroll_frame = ttk.Frame(canvas)

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=LEFT, fill=BOTH, expand=YES)
        scrollbar.pack(side=RIGHT, fill=Y)

        # Variables
        self.var_emp_id = tk.StringVar()
        self.var_age = tk.IntVar(value=32)
        self.var_dept = tk.StringVar(value=DEPARTMENTS[0])
        self.var_rank = tk.StringVar(value=self.rank_list[0])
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

        row = 0

        def add_row(label_txt: str, widget: tk.Widget, r: int) -> None:
            ttk.Label(scroll_frame, text=label_txt).grid(
                row=r, column=0, sticky=W, pady=4, padx=(0, 8)
            )
            widget.grid(row=r, column=1, sticky=EW, pady=4)

        scroll_frame.columnconfigure(1, weight=1)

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

        rank_cb = ttk.Combobox(scroll_frame, values=self.rank_list, textvariable=self.var_rank, state="readonly")
        rank_cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_salary_preview())
        add_row("Rank (ရာထူး)", rank_cb, row)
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

        # Salary Preview Box
        sal_card = ttk.Labelframe(scroll_frame, text="လစာနှင့် ဝင်ငွေ တွက်ချက်မှု (Auto)", padding=8)
        sal_card.grid(row=row, column=0, columnspan=2, sticky=EW, pady=6)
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
        row += 1

        # Action Buttons under Form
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
        # Top: Queued Employees
        queue_box = ttk.Labelframe(parent, text="ခန့်မှန်းရန် စောင့်ဆိုင်းနေသော ဝန်ထမ်းစာရင်း (Queue)", padding=10)
        queue_box.pack(fill=BOTH, expand=YES, pady=(0, 8))

        q_cols = ("Emp_ID", "Age", "Department", "Rank", "Tenure_Years", "Yrs_Promo", "Other_Income_MMK")
        self.queue_tree = ttk.Treeview(queue_box, columns=q_cols, show="headings", height=6)
        for col in q_cols:
            self.queue_tree.heading(col, text=col)
            self.queue_tree.column(col, width=110, anchor=CENTER)
        self.queue_tree.column("Rank", width=180, anchor=W)
        self.queue_tree.pack(fill=BOTH, expand=YES)

        q_actions = ttk.Frame(queue_box, padding=(0, 8, 0, 0))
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
        res_box = ttk.Labelframe(parent, text="ခန့်မှန်းချက် ရလဒ်များ (Prediction Results)", padding=10)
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
        self.res_tree = ttk.Treeview(res_box, columns=r_cols, show="headings", height=9)
        for col in r_cols:
            self.res_tree.heading(col, text=col)
            self.res_tree.column(col, width=110, anchor=CENTER)
        self.res_tree.column("Rank", width=160, anchor=W)
        self.res_tree.column("Decision_Action", width=250, anchor=W)
        self.res_tree.pack(fill=BOTH, expand=YES)

        r_actions = ttk.Frame(res_box, padding=(0, 8, 0, 0))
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
    # def _build_results_area(self, parent: ttk.Frame) -> None:
    #     # Top: Queued Employees
    #     queue_box = ttk.Labelframe(parent, text="ခန့်မှန်းရန် စောင့်ဆိုင်းနေသော ဝန်ထမ်းစာရင်း (Queue)", padding=10)
    #     queue_box.pack(fill=BOTH, expand=YES, pady=(0, 8))

    #     q_cols = ("Emp_ID", "Age", "Department", "Rank", "Tenure_Years", "Yrs_Promo", "Other_Income_MMK")
    #     self.queue_tree = ttk.Treeview(queue_box, columns=q_cols, show="headings", height=6)
    #     for col in q_cols:
    #         self.queue_tree.heading(col, text=col)
    #         self.queue_tree.column(col, width=110, anchor=CENTER)
    #     self.queue_tree.column("Rank", width=180, anchor=W)
    #     self.queue_tree.pack(fill=BOTH, expand=YES)

    #     q_actions = ttk.Frame(queue_box, padding=(0, 8, 0, 0))
    #     q_actions.pack(fill=X)

    #     ttk.Button(
    #         q_actions,
    #         text="ရွေးထားသော ဝန်ထမ်းကို ဖယ်မည်",
    #         command=self._remove_selected_queued,
    #         bootstyle=DANGER_OUTLINE,
    #     ).pack(side=LEFT)

    #     ttk.Button(
    #         q_actions,
    #         text="စာရင်းအားလုံး ရှင်းမည်",
    #         command=self._clear_queue,
    #         bootstyle=WARNING_OUTLINE,
    #     ).pack(side=LEFT, padx=6)

    #     ttk.Button(
    #         q_actions,
    #         text="▶ ခန့်မှန်းချက် ထုတ်မည် (Predict)",
    #         command=self._run_prediction,
    #         bootstyle=PRIMARY,
    #     ).pack(side=RIGHT)

    #     # Bottom: Prediction Results
    #     res_box = ttk.Labelframe(parent, text="ခန့်မှန်းချက် ရလဒ်များ (Prediction Results)", padding=10)
    #     res_box.pack(fill=BOTH, expand=YES)

    #     r_cols = (
    #         "Emp_ID",
    #         "Age",
    #         "Rank",
    #         "Salary_MMK",
    #         "Other_Inc_MMK",
    #         "Leave_Prob_Pct",
    #         "Stay_Prob_Pct",
    #         "Decision_Action",
    #     )
    #     self.res_tree = ttk.Treeview(res_box, columns=r_cols, show="headings", height=9)
    #     for col in r_cols:
    #         self.res_tree.heading(col, text=col)
    #         self.res_tree.column(col, width=110, anchor=CENTER)
    #     self.res_tree.column("Rank", width=160, anchor=W)
    #     self.res_tree.column("Decision_Action", width=250, anchor=W)
    #     self.res_tree.pack(fill=BOTH, expand=YES)

    #     r_actions = ttk.Frame(res_box, padding=(0, 8, 0, 0))
    #     r_actions.pack(fill=X)

    #     ttk.Button(
    #         r_actions,
    #         text="CSV ဖိုင်ထဲ သိမ်းဆည်းမည် (prediction_results.csv)",
    #         command=self._save_results_csv,
    #         bootstyle=SUCCESS,
    #     ).pack(side=LEFT)

    #     ttk.Button(
    #         r_actions,
    #         text="ရှိပြီးသား CSV ဖတ်ကြည့်မည်",
    #         command=self._load_existing_csv,
    #         bootstyle=INFO_OUTLINE,
    #     ).pack(side=LEFT, padx=6)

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
        self.var_rank.set(self.rank_list[0])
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
            messagebox.showerror("Model မရှိပါ", "အရင်ဆုံး 'python train.py' ကို run ပြီး model ဖန်တီးပါ။")
            return
        if not self.queued_records:
            messagebox.showinfo("စာရင်းလွတ်နေပါသည်", "ခန့်မှန်းရန် ဝန်ထမ်းအချက်အလက် အရင်ထည့်သွင်းပါ။")
            return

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
            "Rank": scored["Rank"],
            "Marital": scored["Marital_Status"],
            "Edu": scored["Education_Status"],
            "Yrs_Promo": scored["Years_Since_Promotion"],
            "Salary_MMK": scored["Monthly_Salary_MMK"],
            "Other_Inc_MMK": scored["Other_Income_MMK"],
            "Leave_Prob_Pct": np.round(probs_leave * 100, 1),
            "Stay_Prob_Pct": np.round(probs_stay * 100, 1),
        })
        result_df["Decision_Action"] = [decision_tier(p) for p in result_df["Leave_Prob_Pct"]]

        self.last_scored_df = result_df
        self._populate_results_tree(result_df)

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
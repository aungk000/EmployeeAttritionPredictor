from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from train2m import (
    DEFAULT_ALLOWANCE_MMK,
    EXPECTED_COLUMNS,
    ID_COLUMNS,
    SALARY_SCALE as DEFAULT_SALARY_SCALE,
    compute_salary_mmk,
    enrich_compensation_features,
    normalize_rank,
    prepare_features_for_inference,
    train_attrition_model,
)

matplotlib.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "attrition_model.joblib"
RESULTS_CSV_PATH = BASE_DIR / "prediction_results.csv"

DEFAULT_DEPARTMENTS = [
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


def _extract_estimator_importances(clf: Any, n_features: int) -> np.ndarray | None:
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


def _get_feature_importance_map(pipeline: Any, feature_columns: list[str]) -> dict[str, float]:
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

        sorted_feats = sorted(feature_columns, key=len, reverse=True)
        for full_name, imp in zip(feature_names, importances):
            raw_name = full_name.split("__", 1)[1] if "__" in full_name else full_name
            base_col = raw_name
            for feat in sorted_feats:
                if raw_name == feat or raw_name.startswith(f"{feat}_"):
                    base_col = feat
                    break
            importance_map[base_col] = importance_map.get(base_col, 0.0) + float(imp)
    except Exception:
        pass
    return importance_map


def explain_attrition_reasons(
    row: pd.Series,
    leave_pct: float,
    importance_map: dict[str, float],
) -> str:
    if leave_pct < 25.0:
        return "ထွက်နိုင်ခြေ နည်းပါးသည် (အဓိက ဖိအား/အားနည်းချက် မတွေ့ရပါ)"

    candidates: list[tuple[float, str]] = []

    if "Job_Satisfaction_1to10" in row.index:
        job_sat = float(pd.to_numeric(row.get("Job_Satisfaction_1to10", 7), errors="coerce") or 7)
        if job_sat <= 4:
            candidates.append(
                (importance_map.get("Job_Satisfaction_1to10", 0.12) + (5 - job_sat) * 0.02, "လုပ်ငန်းကျေနပ်မှု နည်းခြင်း")
            )

    if "WorkLife_Balance_1to10" in row.index:
        wlb = float(pd.to_numeric(row.get("WorkLife_Balance_1to10", 7), errors="coerce") or 7)
        if wlb <= 4:
            candidates.append(
                (importance_map.get("WorkLife_Balance_1to10", 0.10) + (5 - wlb) * 0.02, "လုပ်ငန်း/ဘဝ မျှတမှု နည်းခြင်း")
            )

    if "Manager_Support_1to10" in row.index:
        mgr_sup = float(pd.to_numeric(row.get("Manager_Support_1to10", 7), errors="coerce") or 7)
        if mgr_sup <= 4:
            candidates.append(
                (importance_map.get("Manager_Support_1to10", 0.10) + (5 - mgr_sup) * 0.02, "ကြီးကြပ်သူ ပံ့ပိုးမှု နည်းခြင်း")
            )

    if "Promotion_Opportunity_1to10" in row.index:
        promo_opp = float(pd.to_numeric(row.get("Promotion_Opportunity_1to10", 6), errors="coerce") or 6)
        if promo_opp <= 4:
            candidates.append(
                (
                    importance_map.get("Promotion_Opportunity_1to10", 0.10) + (5 - promo_opp) * 0.02,
                    "ရာထူးတိုး အခွင့်အလမ်း နည်းခြင်း",
                )
            )

    if "Years_Since_Promotion" in row.index:
        yrs_promo = float(pd.to_numeric(row.get("Years_Since_Promotion", 0), errors="coerce") or 0)
        if yrs_promo >= 4:
            candidates.append(
                (
                    importance_map.get("Years_Since_Promotion", 0.10) + min(yrs_promo, 10) * 0.01,
                    f"ရာထူးတိုးမရတာ {yrs_promo:g} နှစ် ကြာခြင်း",
                )
            )

    if "Overtime_Hours_Monthly" in row.index:
        overtime = float(pd.to_numeric(row.get("Overtime_Hours_Monthly", 0), errors="coerce") or 0)
        if overtime >= 35:
            candidates.append(
                (
                    importance_map.get("Overtime_Hours_Monthly", 0.10) + min(overtime, 120) * 0.0005,
                    f"လစဉ် OT {overtime:g} နာရီ များခြင်း",
                )
            )

    if "External_Job_Availability" in row.index:
        ext_job = str(row.get("External_Job_Availability", "Medium")).strip()
        if ext_job == "High":
            candidates.append(
                (importance_map.get("External_Job_Availability", 0.10) + 0.03, "ပြင်ပအလုပ်အကိုင် အခွင့်အလမ်း များနေခြင်း")
            )

    # if "Total_Income_MMK" in row.index:
    #     total_inc = float(pd.to_numeric(row.get("Total_Income_MMK", 0), errors="coerce") or 0)
    #     if 0 < total_inc < 380000:
    #         candidates.append(
    #             (importance_map.get("Total_Income_MMK", 0.08) + 0.02, "စုစုပေါင်းဝင်ငွေ နည်းနေခြင်း")
    #         )

    if "Tenure_Years" in row.index:
        tenure = float(pd.to_numeric(row.get("Tenure_Years", 0), errors="coerce") or 0)
        if tenure <= 2 and leave_pct >= 40.0:
            candidates.append(
                (importance_map.get("Tenure_Years", 0.07) + 0.01, "လုပ်သက်နုနယ်သေးခြင်း")
            )

    candidates.sort(key=lambda x: x[0], reverse=True)
    top_reasons = [reason for _, reason in candidates[:3]]
    if top_reasons:
        return "၊ ".join(top_reasons)

    ranked_cols = sorted(importance_map.items(), key=lambda x: x[1], reverse=True)
    top_cols = [col for col, _ in ranked_cols[:2]]
    if top_cols:
        return f"Model ၏ အဓိက သက်ရောက်မှုရှိသော အချက်များ ({'၊ '.join(top_cols)})"
    return "ထွက်နိုင်ခြေ သင့်တင့်/ရှိနေသည် (စာရင်းအင်း ခန့်မှန်းချက်အရ)"


def validate_and_load_training_dataframe(
    raw_df: pd.DataFrame,
) -> tuple[bool, pd.DataFrame | None, list[str]]:
    issues: list[str] = []

    if raw_df.empty:
        return False, None, ["CSV ဖိုင်ထဲတွင် data row များ မရှိပါ။"]

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if "Attrition" not in df.columns and len(df.columns) == len(EXPECTED_COLUMNS):
        issues.append(
            "CSV တွင် column header များ မပါဝင်ပါ။ ပထမဆုံး row တွင် column အမည်များ ထည့်သွင်းပါ။"
        )
        return False, None, issues

    if "Attrition" not in df.columns:
        return False, None, ["ဒီ CSV မှာ Attrition target column မပါတဲ့အတွက် Train လို့ မရပါ"]

    attr_vals = df["Attrition"].astype(str).str.strip()
    bad_attr = sorted({v for v in attr_vals if v not in {"Yes", "No"}})
    if bad_attr:
        issues.append(
            f"'Attrition' column တွင် 'Yes' နှင့် 'No' သာ ရှိရပါမည်။ တွေ့ရှိသော တန်ဖိုးများ: {bad_attr}"
        )
    else:
        df["Attrition"] = attr_vals

    if "Rank" in df.columns:
        df["Rank"] = df["Rank"].map(normalize_rank)
    if "Department" in df.columns:
        df["Department"] = df["Department"].astype(str).str.strip()

    feature_candidates = [
        c for c in df.columns if c != "Attrition" and c not in ID_COLUMNS
    ]
    if not feature_candidates:
        issues.append("Train လုပ်ရန် feature column အနည်းဆုံး ၁ ခု ပါဝင်ရပါမည်။")

    if issues:
        return False, None, issues

    return True, df, []


def validate_and_load_training_csv(
    csv_path: Path,
    salary_scale: dict,
) -> tuple[bool, pd.DataFrame | None, list[str]]:
    try:
        raw_df = pd.read_csv(csv_path)
    except Exception as exc:
        return False, None, [f"CSV ဖိုင်ကို ဖတ်မရပါ: {exc}"]
    return validate_and_load_training_dataframe(raw_df)


def _default_schema(departments_list: list[str], ranks_list: list[str]) -> tuple[str, list[str], dict[str, dict[str, Any]]]:
    feat_cols = [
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
        #"Skill_1to5",
        "Promotion_Opportunity_1to10",
        "External_Job_Availability",
    ]
    schema: dict[str, dict[str, Any]] = {
        "Age": {"type": "numeric", "is_int": True, "min": 18, "max": 65, "default": 32},
        "Department": {"type": "categorical", "choices": list(departments_list), "default": departments_list[0]},
        "Rank": {"type": "categorical", "choices": list(ranks_list), "default": ranks_list[0]},
        "Tenure_Years": {"type": "numeric", "is_int": False, "min": 0.0, "max": 45.0, "default": 5.0},
        "Years_Since_Promotion": {"type": "numeric", "is_int": False, "min": 0.0, "max": 30.0, "default": 2.0},
        "Other_Income_MMK": {"type": "numeric", "is_int": True, "min": 0, "max": 50000000, "default": 0},
        "Overtime_Hours_Monthly": {"type": "numeric", "is_int": True, "min": 0, "max": 200, "default": 10},
        "Job_Satisfaction_1to10": {"type": "numeric", "is_int": True, "min": 1, "max": 10, "default": 7},
        "WorkLife_Balance_1to10": {"type": "numeric", "is_int": True, "min": 1, "max": 10, "default": 7},
        "Manager_Support_1to10": {"type": "numeric", "is_int": True, "min": 1, "max": 10, "default": 7},
        "Marital_Status": {"type": "categorical", "choices": MARITAL_CHOICES, "default": "Married"},
        "Education_Status": {"type": "categorical", "choices": EDU_CHOICES, "default": "Bachelor"},
        #"Skill_1to5": {"type": "numeric", "is_int": True, "min": 1, "max": 5, "default": 3},
        "Promotion_Opportunity_1to10": {"type": "numeric", "is_int": True, "min": 1, "max": 10, "default": 6},
        "External_Job_Availability": {"type": "categorical", "choices": EXT_JOB_CHOICES, "default": "Medium"},
    }
    return "Emp_ID", feat_cols, schema


def _list_available_models() -> list[str]:
    joblib_files = sorted(BASE_DIR.glob("*.joblib"))
    names = [p.name for p in joblib_files]
    for extra_name in st.session_state.loaded_artifacts:
        if extra_name not in names:
            names.append(extra_name)
    return names


def _resolve_model_path(name: str) -> Path | None:
    cleaned = (name or "").strip()
    if not cleaned or cleaned == "(None)":
        return None
    if cleaned in st.session_state.loaded_artifacts and "path" in st.session_state.loaded_artifacts[cleaned]:
        return Path(st.session_state.loaded_artifacts[cleaned]["path"])
    candidate = BASE_DIR / cleaned
    return candidate if candidate.exists() else Path(cleaned)


def _apply_artifact_schema(record: dict[str, Any]) -> None:
    feat_cols = list(record.get("feature_columns", []))
    feat_schema = dict(record.get("feature_schema", {}))
    id_col = str(record.get("id_column", "Emp_ID"))

    if not feat_cols:
        id_col, feat_cols, normalized_schema = _default_schema(
            st.session_state.departments_list,
            st.session_state.ranks_list,
        )
    else:
        normalized_schema = {}
        for col in feat_cols:
            meta = dict(feat_schema.get(col, {}))
            if not meta.get("type"):
                meta = {"type": "numeric", "is_int": False, "default": 0}
            if meta.get("type") == "categorical":
                choices = list(meta.get("choices", []))
                if col == "Department" and not choices:
                    choices = list(st.session_state.departments_list)
                elif col == "Rank" and not choices:
                    choices = list(st.session_state.ranks_list)
                meta["choices"] = choices
                if not meta.get("default") and choices:
                    meta["default"] = choices[0]
            normalized_schema[col] = meta

    st.session_state.active_id_column = id_col
    st.session_state.active_feature_columns = feat_cols
    st.session_state.active_feature_schema = normalized_schema


def _load_artifact_from_path(model_path: Path, apply_to_form: bool = False) -> dict[str, Any]:
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("Invalid model artifact format.")

    record: dict[str, Any] = {
        "path": model_path,
        "name": model_path.name,
        "pipeline": artifact["pipeline"],
        "model_type": str(artifact.get("model_type", "rf")).upper(),
        "feature_columns": list(artifact.get("feature_columns", [])),
        "feature_schema": dict(artifact.get("feature_schema", {})),
        "id_column": str(artifact.get("id_column", "Emp_ID")),
        "salary_scale": dict(artifact.get("salary_scale", DEFAULT_SALARY_SCALE)),
        "departments": list(artifact.get("departments", [])),
        "ranks": list(artifact.get("ranks", [])),
    }

    st.session_state.loaded_artifacts[model_path.name] = record
    if record["salary_scale"]:
        st.session_state.salary_scale = dict(record["salary_scale"])
    if record["departments"]:
        st.session_state.departments_list = list(record["departments"])
    if record["ranks"]:
        st.session_state.ranks_list = list(record["ranks"])

    if apply_to_form:
        _apply_artifact_schema(record)

    return record


def _load_model_into_slot(model_path: Path, slot: int, apply_to_form: bool | None = None) -> bool:
    should_apply = (slot == 1) if apply_to_form is None else apply_to_form
    try:
        rec = _load_artifact_from_path(model_path, apply_to_form=should_apply)
        if slot == 1:
            st.session_state.selected_model_1 = rec["name"]
        else:
            st.session_state.selected_model_2 = rec["name"]
        return True
    except Exception as exc:
        st.error(f"{model_path.name} ကို ဖတ်၍ မရပါ:\n{exc}")
        return False


def _init_session_state() -> None:
    if "initialized" in st.session_state:
        return

    st.session_state.initialized = True
    st.session_state.loaded_artifacts = {}
    st.session_state.salary_scale = dict(DEFAULT_SALARY_SCALE)
    st.session_state.departments_list = list(DEFAULT_DEPARTMENTS)
    st.session_state.ranks_list = list(DEFAULT_SALARY_SCALE.keys())

    id_col, feat_cols, schema = _default_schema(
        st.session_state.departments_list,
        st.session_state.ranks_list,
    )
    st.session_state.active_id_column = id_col
    st.session_state.active_feature_columns = feat_cols
    st.session_state.active_feature_schema = schema

    st.session_state.queued_records = []
    st.session_state.last_scored_df = pd.DataFrame()
    st.session_state.validated_train_df = None
    st.session_state.train_log = []
    st.session_state.selected_model_1 = ""
    st.session_state.selected_model_2 = "(None)"
    st.session_state.form_nonce = 0

    initial_model: Path | None = None
    if DEFAULT_MODEL_PATH.exists():
        initial_model = DEFAULT_MODEL_PATH
    else:
        joblib_files = sorted(BASE_DIR.glob("*.joblib"))
        if joblib_files:
            initial_model = joblib_files[0]

    if initial_model:
        try:
            rec = _load_artifact_from_path(initial_model, apply_to_form=True)
            st.session_state.selected_model_1 = rec["name"]
        except Exception:
            pass


def _append_train_log(line: str) -> None:
    st.session_state.train_log.append(line)


def _render_header() -> None:
    col_title, col_status = st.columns([3, 2])
    with col_title:
        st.title("ဝန်ထမ်းထွက်နှုန်း ခန့်မှန်းခြင်းနှင့် ထိန်းသိမ်းမှု အကြံပြုစနစ်")
    with col_status:
        m1 = st.session_state.selected_model_1.strip()
        m2 = st.session_state.selected_model_2.strip()
        active_names = [n for n in [m1, m2] if n and n != "(None)"]
        if not active_names:
            st.error("No Model Loaded")
        elif len(active_names) == 1:
            st.success(f"Active Model: {active_names[0]}")
        else:
            st.success(f"Active Models (2): {active_names[0]} vs {active_names[1]}")


def _render_entry_tab() -> None:
    st.subheader("ရှိပြီးသား ဝန်ထမ်း CSV ဖိုင် Upload လုပ်၍ စာရင်းထဲ ထည့်သွင်းခြင်း")

    uploaded_csv = st.file_uploader(
        "ဝန်ထမ်း CSV ဖိုင် ရွေးချယ်ရန်",
        type=["csv"],
        key="entry_csv_uploader",
    )

    if uploaded_csv is not None and st.button("CSV မှ ဝန်ထမ်းများ ထည့်မည်", type="primary"):
        try:
            df = pd.read_csv(uploaded_csv)
            df.columns = [str(c).strip() for c in df.columns]

            if "Rank" in df.columns:
                df["Rank"] = df["Rank"].map(normalize_rank)

            m1_name = st.session_state.selected_model_1.strip()
            m1_art = st.session_state.loaded_artifacts.get(m1_name, {})
            salary_scale = m1_art.get("salary_scale", st.session_state.salary_scale)

            df = enrich_compensation_features(
                df,
                salary_scale=salary_scale,
                allowance_mmk=DEFAULT_ALLOWANCE_MMK,
            )

            added = 0
            id_col = st.session_state.active_id_column
            for _, row in df.iterrows():
                emp_id = ""
                if id_col in df.columns:
                    emp_id = str(row.get(id_col, "")).strip()
                elif "Emp_ID" in df.columns:
                    emp_id = str(row.get("Emp_ID", "")).strip()
                if not emp_id or emp_id.lower() == "nan":
                    emp_id = f"EMP{151 + len(st.session_state.queued_records)}"

                rec: dict[str, Any] = {
                    id_col: emp_id,
                    "Emp_ID": emp_id,
                }
                for col in st.session_state.active_feature_columns:
                    meta = st.session_state.active_feature_schema.get(col, {"type": "numeric", "default": 0})
                    has_col = col in df.columns and pd.notna(row.get(col))
                    val = row.get(col) if has_col else meta.get("default", 0)

                    if meta.get("type") == "categorical":
                        s_val = "" if pd.isna(val) else str(val).strip()
                        if col == "Rank":
                            s_val = normalize_rank(s_val)
                        rec[col] = s_val
                    else:
                        n_val = pd.to_numeric(val, errors="coerce")
                        if pd.isna(n_val):
                            n_val = float(meta.get("default", 0) or 0)
                        rec[col] = int(round(float(n_val))) if bool(meta.get("is_int", False)) else float(n_val)

                st.session_state.queued_records.append(rec)
                added += 1

            st.success(
                f"ဝန်ထမ်း {added} ဦးကို Queue စာရင်းထဲ ထည့်သွင်းပြီးပါပြီ။ '၂။ ခန့်မှန်းခြင်း' Tab တွင် Predict လုပ်နိုင်ပါသည်။"
            )
        except Exception as exc:
            st.error(f"CSV Import မအောင်မြင်ပါ: {exc}")

    st.divider()
    st.subheader("ဝန်ထမ်း အချက်အလက် Form (Model ၏ Feature Schema အတိုင်း အလိုအလျောက် ပြောင်းလဲသည်)")

    nonce = st.session_state.form_nonce
    default_emp_id = f"EMP{151 + len(st.session_state.queued_records)}"

    with st.form("employee_entry_form", clear_on_submit=False):
        emp_id_input = st.text_input(
            f"{st.session_state.active_id_column} (ID)",
            value=default_emp_id,
            key=f"emp_id_{nonce}",
        )

        field_inputs: dict[str, Any] = {}
        for col in st.session_state.active_feature_columns:
            meta = st.session_state.active_feature_schema.get(col, {"type": "numeric", "default": 0})
            ftype = meta.get("type", "numeric")
            widget_key = f"field_{nonce}_{col}"

            if ftype == "categorical":
                choices = list(meta.get("choices", []))
                default_val = str(meta.get("default", choices[0] if choices else ""))
                if choices:
                    if default_val not in choices:
                        choices = [default_val] + choices
                    field_inputs[col] = st.selectbox(
                        col,
                        options=choices,
                        index=choices.index(default_val),
                        key=widget_key,
                    )
                else:
                    field_inputs[col] = st.text_input(col, value=default_val, key=widget_key)
            else:
                is_int = bool(meta.get("is_int", False))
                default_raw = meta.get("default", 0)
                try:
                    default_num = int(round(float(default_raw))) if is_int else float(default_raw)
                except Exception:
                    default_num = 0 if is_int else 0.0

                if is_int:
                    field_inputs[col] = st.number_input(
                        col,
                        value=int(default_num),
                        step=1,
                        key=widget_key,
                    )
                else:
                    field_inputs[col] = st.number_input(
                        col,
                        value=float(default_num),
                        format="%.2f",
                        key=widget_key,
                    )

        col_add, col_clear = st.columns([1, 1])
        submitted = col_add.form_submit_button("+ စာရင်းထဲ ထည့်မည်", type="primary")
        cleared = col_clear.form_submit_button("Clear Form")

        if cleared:
            st.session_state.form_nonce += 1
            st.rerun()

        if submitted:
            emp_id = emp_id_input.strip() or default_emp_id
            id_col = st.session_state.active_id_column
            record: dict[str, Any] = {
                id_col: emp_id,
                "Emp_ID": emp_id,
            }

            try:
                for col in st.session_state.active_feature_columns:
                    meta = st.session_state.active_feature_schema.get(col, {"type": "numeric", "default": 0})
                    ftype = meta.get("type", "numeric")
                    raw_val = field_inputs[col]

                    if ftype == "categorical":
                        str_val = str(raw_val).strip()
                        if col == "Rank":
                            str_val = normalize_rank(str_val)
                        record[col] = str_val
                    else:
                        num_val = pd.to_numeric(raw_val, errors="coerce")
                        if pd.isna(num_val):
                            raise ValueError(f"'{col}' အတွက် ဂဏန်းတန်ဖိုး မှန်ကန်စွာ ထည့်သွင်းပါ။")
                        if bool(meta.get("is_int", False)):
                            record[col] = int(round(float(num_val)))
                        else:
                            record[col] = float(num_val)

                if "Rank" in record and "Monthly_Salary_MMK" not in record:
                    yrs_p = float(record.get("Years_Since_Promotion", 0.0) or 0.0)
                    record["Monthly_Salary_MMK"] = compute_salary_mmk(
                        str(record["Rank"]),
                        yrs_p,
                        salary_scale=st.session_state.salary_scale,
                        fallback_salary=0,
                    )

                st.session_state.queued_records.append(record)
                st.success(f"{emp_id} ကို Queue စာရင်းထဲ ထည့်သွင်းပြီးပါပြီ။")
            except ValueError as exc:
                st.error(f"ထည့်သွင်းမှု မမှန်ကန်ပါ: {exc}")


def _render_predict_tab() -> None:
    st.subheader("ခန့်မှန်းရန် Model ရွေးချယ်ခြင်း (အများဆုံး Model ၂ ခု နှိုင်းယှဉ်နိုင်သည်)")

    model_names = _list_available_models()
    col_m1, col_up1, col_m2, col_up2 = st.columns([2, 1.5, 2, 1.5])

    with col_m1:
        options_1 = model_names if model_names else [""]
        current_1 = st.session_state.selected_model_1
        idx_1 = options_1.index(current_1) if current_1 in options_1 else 0
        chosen_1 = st.selectbox("Model 1:", options=options_1, index=idx_1, key="sb_model_1")
        if chosen_1 and chosen_1 != st.session_state.selected_model_1:
            path_1 = _resolve_model_path(chosen_1)
            if path_1 and path_1.exists():
                _load_model_into_slot(path_1, slot=1, apply_to_form=True)
                st.rerun()

    with col_up1:
        up_1 = st.file_uploader("Upload Model 1 (.joblib)", type=["joblib"], key="upload_m1")
        if up_1 is not None:
            temp_path_1 = BASE_DIR / up_1.name
            temp_path_1.write_bytes(up_1.getbuffer())
            if _load_model_into_slot(temp_path_1, slot=1, apply_to_form=True):
                st.rerun()

    with col_m2:
        options_2 = ["(None)"] + model_names
        current_2 = st.session_state.selected_model_2
        idx_2 = options_2.index(current_2) if current_2 in options_2 else 0
        chosen_2 = st.selectbox("Model 2 (Optional):", options=options_2, index=idx_2, key="sb_model_2")
        if chosen_2 != st.session_state.selected_model_2:
            if chosen_2 != "(None)" and chosen_2 == st.session_state.selected_model_1:
                st.warning(
                    "နှိုင်းယှဉ်ရန် Model 1 နှင့် Model 2 ကို မတူညီသော Model နှစ်ခု ရွေးချယ်ပါ (သို့မဟုတ် Model 2 ကို '(None)' ထားပါ)။"
                )
                st.session_state.selected_model_2 = "(None)"
            else:
                st.session_state.selected_model_2 = chosen_2
                path_2 = _resolve_model_path(chosen_2)
                if path_2 and path_2.exists():
                    _load_model_into_slot(path_2, slot=2, apply_to_form=False)
            st.rerun()

    with col_up2:
        up_2 = st.file_uploader("Upload Model 2 (.joblib)", type=["joblib"], key="upload_m2")
        if up_2 is not None:
            if up_2.name == st.session_state.selected_model_1:
                st.warning("Model 1 နှင့် တူနေသော Model ကို Model 2 အဖြစ် မရွေးချယ်ပါ။")
            else:
                temp_path_2 = BASE_DIR / up_2.name
                temp_path_2.write_bytes(up_2.getbuffer())
                if _load_model_into_slot(temp_path_2, slot=2, apply_to_form=False):
                    st.rerun()

    st.divider()
    st.subheader("ခန့်မှန်းရန် စောင့်ဆိုင်းနေသော ဝန်ထမ်းစာရင်း (Queue)")

    if st.session_state.queued_records:
        queue_df = pd.DataFrame(st.session_state.queued_records)
        st.dataframe(queue_df, use_container_width=True, hide_index=True)

        q_col1, q_col2, q_col3 = st.columns([1.5, 1.5, 2])
        with q_col1:
            emp_ids_in_queue = [
                str(r.get(st.session_state.active_id_column, r.get("Emp_ID", f"Row {i}")))
                for i, r in enumerate(st.session_state.queued_records)
            ]
            to_remove = st.selectbox("ဖယ်ရှားရန် ဝန်ထမ်း", options=emp_ids_in_queue, key="remove_emp_select")
            if st.button("ရွေးထားသော ဝန်ထမ်းကို ဖယ်မည်"):
                st.session_state.queued_records = [
                    r
                    for i, r in enumerate(st.session_state.queued_records)
                    if str(r.get(st.session_state.active_id_column, r.get("Emp_ID", f"Row {i}"))) != to_remove
                ]
                st.rerun()

        with q_col2:
            if st.button("စာရင်းအားလုံး ရှင်းမည်"):
                st.session_state.queued_records.clear()
                st.rerun()

        with q_col3:
            if st.button("▶ ခန့်မှန်းချက် ထုတ်မည် (Predict)", type="primary"):
                _run_prediction()
    else:
        st.info("Queue စာရင်း လွတ်နေပါသည်။ '၁။ ဝန်ထမ်းအချက်အလက်ထည့်သွင်းခြင်း' Tab မှ ဝန်ထမ်းများ ထည့်သွင်းပါ။")

    st.divider()
    st.subheader("ခန့်မှန်းချက် ရလဒ်များ (Prediction Results)")

    if not st.session_state.last_scored_df.empty:
        disp_df = st.session_state.last_scored_df.copy()
        if "Salary_MMK" in disp_df.columns:
            disp_df["Salary_MMK"] = disp_df["Salary_MMK"].apply(
                lambda v: f"{int(pd.to_numeric(v, errors='coerce')):,}"
                if pd.notna(pd.to_numeric(v, errors="coerce")) and float(pd.to_numeric(v, errors="coerce")) > 0
                else "-"
            )
        st.dataframe(disp_df, use_container_width=True, hide_index=True)

        r_col1, r_col2, r_col3 = st.columns([2, 2, 2])
        with r_col1:
            if st.button("CSV ဖိုင်ထဲ သိမ်းဆည်းမည် (prediction_results.csv)", type="primary"):
                if RESULTS_CSV_PATH.exists():
                    existing_df = pd.read_csv(RESULTS_CSV_PATH)
                    combined_df = pd.concat(
                        [existing_df, st.session_state.last_scored_df],
                        ignore_index=True,
                    )
                    combined_df = combined_df.drop_duplicates(subset=["Emp_ID"], keep="last")
                else:
                    combined_df = st.session_state.last_scored_df.copy()

                combined_df.to_csv(RESULTS_CSV_PATH, index=False, encoding="utf-8-sig")
                st.success(f"CSV ဖိုင်ထဲ သိမ်းဆည်းပြီးပါပြီ:\n{RESULTS_CSV_PATH}")

        with r_col2:
            csv_bytes = st.session_state.last_scored_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                label="Download Results CSV",
                data=csv_bytes,
                file_name="prediction_results.csv",
                mime="text/csv",
            )

        with r_col3:
            existing_res_file = st.file_uploader(
                "ရှိပြီးသား CSV ဖတ်ကြည့်မည်",
                type=["csv"],
                key="load_existing_results_csv",
            )
            if existing_res_file is not None:
                df = pd.read_csv(existing_res_file)
                if "M1_Leave_Pct" not in df.columns and "Leave_Prob_Pct" in df.columns:
                    df["M1_Leave_Pct"] = df["Leave_Prob_Pct"].astype(str) + "%"
                if "M2_Leave_Pct" not in df.columns:
                    df["M2_Leave_Pct"] = "-"
                if "Risk_Reasons" not in df.columns:
                    df["Risk_Reasons"] = ""
                st.session_state.last_scored_df = df
                st.rerun()
    else:
        st.info("ခန့်မှန်းချက် ရလဒ်များ မရှိသေးပါ။")


def _run_prediction() -> None:
    selected_names: list[str] = []
    for raw_name in [st.session_state.selected_model_1.strip(), st.session_state.selected_model_2.strip()]:
        if raw_name and raw_name != "(None)" and raw_name not in selected_names:
            selected_names.append(raw_name)

    models_to_use: list[dict[str, Any]] = []
    for name in selected_names[:2]:
        path = _resolve_model_path(name)
        if path and path.exists():
            models_to_use.append(_load_artifact_from_path(path, apply_to_form=False))

    if not models_to_use:
        st.error("အရင်ဆုံး Model 1 ကို ရွေးချယ်/Upload လုပ်ပါ သို့မဟုတ် '၄။ Train model' Tab မှ train ပါ။")
        return

    if not st.session_state.queued_records:
        st.info("ခန့်မှန်းရန် ဝန်ထမ်းအချက်အလက် အရင်ထည့်သွင်းပါ။")
        return

    try:
        m1_art = models_to_use[0]
        m2_art = models_to_use[1] if len(models_to_use) > 1 else None

        raw_queue_df = pd.DataFrame(st.session_state.queued_records)
        scored_1 = enrich_compensation_features(
            raw_queue_df,
            salary_scale=m1_art["salary_scale"],
            allowance_mmk=DEFAULT_ALLOWANCE_MMK,
        )
        X1 = prepare_features_for_inference(
            scored_1,
            feature_columns=m1_art["feature_columns"],
            feature_schema=m1_art.get("feature_schema", {}),
        )
        probs_1 = m1_art["pipeline"].predict_proba(X1)[:, 1]
        pcts_1 = np.round(probs_1 * 100, 1)

        if m2_art is not None:
            scored_2 = enrich_compensation_features(
                raw_queue_df,
                salary_scale=m2_art["salary_scale"],
                allowance_mmk=DEFAULT_ALLOWANCE_MMK,
            )
            X2 = prepare_features_for_inference(
                scored_2,
                feature_columns=m2_art["feature_columns"],
                feature_schema=m2_art.get("feature_schema", {}),
            )
            probs_2 = m2_art["pipeline"].predict_proba(X2)[:, 1]
            pcts_2 = np.round(probs_2 * 100, 1)
        else:
            pcts_2 = None

        imp_1 = _get_feature_importance_map(m1_art["pipeline"], m1_art["feature_columns"])
        imp_2 = (
            _get_feature_importance_map(m2_art["pipeline"], m2_art["feature_columns"])
            if m2_art is not None
            else {}
        )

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

        id_col = m1_art.get("id_column", "Emp_ID")
        emp_ids = (
            scored_1[id_col].astype(str)
            if id_col in scored_1.columns
            else (
                scored_1["Emp_ID"].astype(str)
                if "Emp_ID" in scored_1.columns
                else pd.Series([f"ROW_{i + 1}" for i in range(len(scored_1))], index=scored_1.index)
            )
        )

        m1_col_name = f"M1: {m1_art['name']} (%)"
        m2_col_name = f"M2: {m2_art['name']} (%)" if m2_art is not None else "M2: -"

        result_df = pd.DataFrame(
            {
                "Emp_ID": emp_ids,
                "Department": scored_1["Department"] if "Department" in scored_1.columns else "-",
                "Rank": scored_1["Rank"] if "Rank" in scored_1.columns else "-",
                "Salary_MMK": scored_1["Monthly_Salary_MMK"] if "Monthly_Salary_MMK" in scored_1.columns else 0,
                m1_col_name: m1_disp,
                m2_col_name: m2_disp,
                "Effective_Leave_Pct": eff_pcts,
                "Decision_Action": actions,
                "Risk_Reasons": reasons_list,
            }
        )

        st.session_state.last_scored_df = result_df
        st.success("ခန့်မှန်းချက် ပြီးစီးပါပြီ။")
    except Exception as exc:
        st.error(f"ခန့်မှန်းချက် ထုတ်မရပါ: {exc}")


def _render_dashboard_tab() -> None:
    st.subheader("ခန့်မှန်းထားသော ဝန်ထမ်းများ၏ ထွက်နိုင်ခြေ Dashboard")

    df = st.session_state.last_scored_df
    if df is None or df.empty:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("စုစုပေါင်း ဝန်ထမ်း", "0")
        c2.metric("High Risk (≥65%)", "0")
        c3.metric("Medium Risk (40-64%)", "0")
        c4.metric("Low Risk (<40%)", "0")
        c5.metric("ပျမ်းမျှ Leave %", "0.0%")
        st.info("No Prediction Data Yet — '၂။ ခန့်မှန်းခြင်း' Tab တွင် Predict အရင်လုပ်ပါ။")
        return

    prob_col = "Effective_Leave_Pct" if "Effective_Leave_Pct" in df.columns else "Leave_Prob_Pct"
    probs = pd.to_numeric(df[prob_col], errors="coerce").fillna(0.0)
    high_cnt = int((probs >= 65.0).sum())
    med_cnt = int(((probs >= 40.0) & (probs < 65.0)).sum())
    low_cnt = int((probs < 40.0).sum())
    total_cnt = len(df)
    avg_prob = float(probs.mean())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("စုစုပေါင်း ဝန်ထမ်း", f"{total_cnt} ဦး")
    c2.metric("High Risk (≥65%)", f"{high_cnt} ဦး")
    c3.metric("Medium Risk (40-64%)", f"{med_cnt} ဦး")
    c4.metric("Low Risk (<40%)", f"{low_cnt} ဦး")
    c5.metric("ပျမ်းမျှ Leave %", f"{avg_prob:.1f}%")

    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.markdown("**Risk Tier ခွဲခြားမှု (Count)**")
        fig_risk, ax_risk = plt.subplots(figsize=(5.5, 4.2), dpi=100)
        tiers = ["High Risk", "Medium Risk", "Low Risk"]
        counts = [high_cnt, med_cnt, low_cnt]
        colors = ["#d9534f", "#f0ad4e", "#5cb85c"]
        bars = ax_risk.bar(tiers, counts, color=colors, width=0.5)
        ax_risk.set_ylabel("Employees")
        ax_risk.set_ylim(0, max(counts + [1]) + 1)
        for bar, cnt in zip(bars, counts):
            ax_risk.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                str(cnt),
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        fig_risk.tight_layout()
        st.pyplot(fig_risk)
        plt.close(fig_risk)

    with chart_right:
        st.markdown("**ဝန်ထမ်းအလိုက် ထွက်နိုင်ခြေ (Leave Prob %)**")
        fig_emp, ax_emp = plt.subplots(figsize=(6.5, 4.2), dpi=100)
        sub_df = df.head(15).copy()
        emp_labels = sub_df["Emp_ID"].astype(str).tolist()
        emp_probs = pd.to_numeric(sub_df[prob_col], errors="coerce").fillna(0.0).tolist()
        bar_cols = [
            "#d9534f" if p >= 65.0 else ("#f0ad4e" if p >= 40.0 else "#5cb85c")
            for p in emp_probs
        ]
        y_pos = np.arange(len(emp_labels))
        hbars = ax_emp.barh(y_pos, emp_probs, color=bar_cols)
        ax_emp.set_yticks(y_pos)
        ax_emp.set_yticklabels(emp_labels)
        ax_emp.invert_yaxis()
        ax_emp.set_xlim(0, 108)
        ax_emp.set_xlabel("Leave Probability (%)")
        for bar, p in zip(hbars, emp_probs):
            ax_emp.text(
                bar.get_width() + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f"{p:.1f}%",
                va="center",
                fontsize=8,
            )
        fig_emp.tight_layout()
        st.pyplot(fig_emp)
        plt.close(fig_emp)


def _render_train_tab() -> None:
    st.subheader("CSV ဖိုင် စစ်ဆေးခြင်း၊ Model လေ့ကျင့်ခြင်းနှင့် သိမ်းဆည်းခြင်း (.joblib)")

    default_csv = BASE_DIR / "hr_attrition_150.csv"
    csv_source_mode = st.radio(
        "Training CSV ရင်းမြစ်",
        options=["Upload CSV File", "Default Path (hr_attrition_150.csv)"],
        horizontal=True,
    )

    uploaded_train_file = None
    if csv_source_mode == "Upload CSV File":
        uploaded_train_file = st.file_uploader(
            "Training CSV ဖိုင် ရွေးချယ်ရန်",
            type=["csv"],
            key="train_csv_uploader",
        )
    else:
        st.text_input("CSV Path", value=str(default_csv), disabled=True)

    dept_options = ["All"] + list(st.session_state.departments_list)
    if st.session_state.validated_train_df is not None and "Department" in st.session_state.validated_train_df.columns:
        csv_depts = sorted(
            {
                str(d).strip()
                for d in st.session_state.validated_train_df["Department"].dropna()
                if str(d).strip()
            }
        )
        dept_options = ["All"] + csv_depts

    selected_dept = st.selectbox("Filter Department (ဌာနအလိုက်):", options=dept_options)
    selected_model_label = st.selectbox(
        "Model အမျိုးအစား (Algorithm):",
        options=list(MODEL_TYPE_OPTIONS.keys()),
    )

    m_type = MODEL_TYPE_OPTIONS.get(selected_model_label, "rf")
    safe_dept = "".join(ch if ch.isalnum() else "_" for ch in selected_dept).strip("_")
    dept_suffix = "" if selected_dept == "All" or not safe_dept else f"_{safe_dept}"
    suggested_name = (
        "attrition_model.joblib"
        if m_type == "rf" and selected_dept == "All"
        else f"model_{m_type}{dept_suffix}.joblib"
    )

    out_model_name = st.text_input("ထုတ်မည့် Model ဖိုင်အမည် (.joblib):", value=suggested_name)
    set_active_after_train = st.checkbox(
        "Train ပြီးပါက Model 1 အဖြစ် ရွေးချယ်ပြီး Form Schema ကိုပါ ပြောင်းလဲမည်",
        value=True,
    )

    col_v, col_t = st.columns([1, 1.5])
    validate_clicked = col_v.button("1. CSV Format စစ်ဆေးမည်")
    train_clicked = col_t.button("2. Model စတင် Train မည် (.joblib)", type="primary")

    def run_validation() -> bool:
        st.session_state.train_log = []
        st.session_state.validated_train_df = None

        if csv_source_mode == "Upload CSV File":
            if uploaded_train_file is None:
                _append_train_log("[INVALID] CSV ဖိုင် upload မလုပ်ရသေးပါ။")
                st.error("အရင်ဆုံး CSV ဖိုင်ကို upload လုပ်ပါ။")
                return False
            _append_train_log(f"Checking uploaded CSV format: {uploaded_train_file.name}")
            try:
                raw_df = pd.read_csv(uploaded_train_file)
            except Exception as exc:
                _append_train_log(f"[INVALID] CSV ဖိုင်ကို ဖတ်မရပါ: {exc}")
                st.error(f"CSV ဖိုင်ကို ဖတ်မရပါ: {exc}")
                return False
            ok, valid_df, issues = validate_and_load_training_dataframe(raw_df)
        else:
            if not default_csv.exists():
                _append_train_log(f"[INVALID] CSV ဖိုင် မတွေ့ပါ: {default_csv}")
                st.error(f"CSV ဖိုင်ကို မတွေ့ရှိပါ:\n{default_csv}")
                return False
            _append_train_log(f"Checking CSV format: {default_csv}")
            ok, valid_df, issues = validate_and_load_training_csv(
                default_csv,
                st.session_state.salary_scale,
            )

        if not ok or valid_df is None:
            _append_train_log("\n[TRAIN မလုပ်နိုင်ပါ - အောက်ပါအတိုင်း ပြင်ဆင်ပါ]")
            for idx, msg in enumerate(issues, start=1):
                _append_train_log(f"  {idx}. {msg}")
            st.warning("\n".join(f"- {m}" for m in issues))
            return False

        st.session_state.validated_train_df = valid_df
        feat_cols = [c for c in valid_df.columns if c != "Attrition" and c not in ID_COLUMNS]
        _append_train_log(
            f"[VALID] 'Attrition' column တွေ့ရှိပါသည် ({len(valid_df)} rows)။\n"
            f"  - Feature columns ({len(feat_cols)}): {', '.join(feat_cols)}"
        )
        return True

    if validate_clicked:
        run_validation()

    if train_clicked:
        if not run_validation():
            pass
        else:
            assert st.session_state.validated_train_df is not None
            clean_name = (out_model_name or "attrition_model.joblib").strip()
            if not clean_name.endswith(".joblib"):
                clean_name += ".joblib"
            out_path = BASE_DIR / clean_name

            try:
                if selected_dept != "All":
                    _append_train_log(f"Filtering Department == '{selected_dept}'...")
                _append_train_log(f"Training model_type == '{m_type}'...")

                summary = train_attrition_model(
                    df=st.session_state.validated_train_df,
                    output_model_path=out_path,
                    department=selected_dept,
                    model_type=m_type,
                    salary_scale=st.session_state.salary_scale,
                )

                auc = summary.get("auc")
                report = summary.get("report", "")
                saved_path: Path = summary["model_path"]

                _append_train_log(f"\nModel Type: {summary.get('model_type', m_type)}")
                if auc is not None:
                    _append_train_log(f"Test ROC-AUC: {auc:.3f}\n")
                else:
                    _append_train_log("\nTest ROC-AUC: N/A (single class in test split)\n")
                if report:
                    _append_train_log(str(report))
                _append_train_log(f"Saved model successfully -> {saved_path}")

                if set_active_after_train:
                    _load_model_into_slot(saved_path, slot=1, apply_to_form=True)

                auc_text = f"{auc:.3f}" if auc is not None else "N/A"
                st.success(
                    f"Model ({summary.get('model_type', m_type)}) ကို သိမ်းဆည်းပြီးပါပြီ:\n{saved_path}\n\nTest ROC-AUC: {auc_text}"
                )
            except Exception as exc:
                _append_train_log(f"\n[ERROR] {exc}")
                st.error(f"Train မအောင်မြင်ပါ: {exc}")

    st.divider()
    st.subheader("Schema Validation & Training Evaluation Log")
    log_text = "\n".join(st.session_state.train_log)
    st.code(log_text if log_text else "No training logs yet.", language="text")


def main() -> None:
    st.set_page_config(
        page_title="ဝန်ထမ်းထွက်နှုန်း ခန့်မှန်းရေးစနစ် (Employee Attrition Predictor)",
        layout="wide",
    )
    _init_session_state()
    _render_header()

    tab_train, tab_input, tab_predict, tab_dashboard = st.tabs(
        [
            "၁။ Train model",
            "၂။ ဝန်ထမ်းအချက်အလက်ထည့်သွင်းခြင်း",
            "၃။ ခန့်မှန်းခြင်း",
            "၄။ Dashboard"
        ]
    )

    with tab_input:
        _render_entry_tab()
    with tab_predict:
        _render_predict_tab()
    with tab_dashboard:
        _render_dashboard_tab()
    with tab_train:
        _render_train_tab()


if __name__ == "__main__":
    main()
import os
import re
import gc
import random
import numpy as np

# Compatibility shims for legacy NumPy scalar aliases on NumPy >= 1.24 / 2.x
_NP_LEGACY_ALIASES = {
    "long": np.int_,
    "ulong": np.uint,
    "int": int,
    "float": float,
    "bool": bool,
    "object": object,
    "str": str,
}
for _alias, _target in _NP_LEGACY_ALIASES.items():
    if not hasattr(np, _alias):
        setattr(np, _alias, _target)

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import stats
from scipy.special import logit

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    accuracy_score,
    f1_score,
    brier_score_loss,
)
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

import shap


# ==========================================
# 0. Reproducibility & Config
# ==========================================
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)


seed_everything(42)

CALIBRATION_METHOD = "platt"  # "platt" or "isotonic"
MIN_SAMPLES_FOR_ISOTONIC = 150  # 验证集样本较少时自动回退 Platt，防止阶梯过拟合
USE_PRE_LASSO_MINMAX_NUM_ONLY = True  # 仅对数值特征做 [0, 1] 归一化（不破坏 OneHot 0/1 结构）
USE_VAL_OPTIMAL_THRESHOLD = True  # 在验证集上按 Youden 指数寻优阈值，同时保留 0.5 基准指标

# OSTA 基准对比设置
USE_OSTA_BENCHMARK = True
OSTA_AGE_COL = None     # 若自动匹配失败，请手动填入 Excel 中“年龄”的真实列名，例如 "Age" 或 "年龄"
OSTA_WEIGHT_COL = None  # 若自动匹配失败，请手动填入 Excel 中“体重”的真实列名，例如 "Weight" 或 "体重"

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42
SHAP_MAX_EVAL_SAMPLES = 100  # 统一各模型 SHAP 评估样本上限，保证对比口径一致
SHAP_BG_SAMPLES = 50
BEESWARM_COMBINED_BASE = "all_models_shap_beeswarm_combined"
TIFF_DPI = 600  # 600 DPI 高清线条图，满足医学期刊投稿要求
OUTPUT_FIG_DIR = "."
OUTPUT_XLSX = "model_comparison_optimized.xlsx"
ROC_COMBINED_BASE = "all_models_roc_combined"

MODEL_ABBR_MAP = {
    "Logistic Regression": "LR",
    "Random Forest": "RF",
    "Gradient Boosting": "GB",
    "Extra Trees": "ET",
    "Support Vector Machine": "SVM",
    "K-Nearest Neighbors": "KNN",
    "Decision Tree": "DT",
    "OSTA": "OSTA",
}


def get_model_abbr(name: str) -> str:
    return MODEL_ABBR_MAP.get(name, name)


def clean_feature_label(label: str) -> str:
    return str(label).strip()


# 默认采用更均衡的 7 : 2 : 1 切分（Train 70%, Val 20%, Test 10%）
W_TRAIN, W_VAL, W_TEST = 7, 2, 1

# Data cleaning & preprocessing parameters
# 若确认某些列为 LIS 导出错误且暂未在 Excel 中修复，可将真实列名填入此处临时剔除
DROP_COLS = []
WINSOR_LOWER = 0.01
WINSOR_UPPER = 0.99
SKEW_THRESHOLD = 1.5
NUMERIC_COERCE_RATIO = 0.8  # 非数值列中可解析为数字的比例阈值，防止连续变量误入 OneHot

# Collinearity & LASSO feature selection parameters (fit on Train only)
USE_CORR_FILTER = True
CORR_THRESHOLD = 0.85
USE_VIF_FILTER = True
VIF_THRESHOLD = 10.0
MAX_VIF_DROPS = 20

USE_LASSO_SELECTION = True  # 强制统一使用 LASSO 筛选后的特征进行全部模型构建与 SHAP 分析
LASSO_COEF_EPS = 1e-3  # 提高系数过滤阈值，剔除极小权重特征（原为 1e-4）
LASSO_C_MIN = 1e-3  # 更强的正则化下界（更少特征）
LASSO_C_MAX = 5.0  # 限制 C 上界，避免过弱正则化导致特征过多（原为 10^1.5 ≈ 31.6）
LASSO_C_STEPS = 30
LASSO_USE_1SE_RULE = True  # 启用 1-SE 准则，在性能相近时优先选特征更少的 C
MAX_LASSO_FEATURES = 8  # 最多保留的 LASSO 特征数（设为 None 则不强制截断）


def load_excel_auto_engine(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xls":
        try:
            return pd.read_excel(path, engine="xlrd")
        except ImportError as exc:
            raise ImportError(
                "Reading .xls requires 'xlrd>=2.0.1'. Install via `pip install \"xlrd>=2.0.1\"` "
                "or convert the file to .xlsx and use engine='openpyxl'."
            ) from exc
    return pd.read_excel(path, engine="openpyxl")


def audit_raw_data(df: pd.DataFrame, target_col: str, drop_cols: list):
    """源数据异常值与量纲快速审计，提前暴露导出错误或单位错位。"""
    print("\n" + "=" * 60)
    print("[Data Audit] Checking extreme values & negative entries before preprocessing:")
    print("=" * 60)
    target_col = str(target_col).strip()
    flagged = 0
    for col in df.columns:
        col_clean = str(col).strip()
        if col_clean == target_col or col_clean in drop_cols:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) == 0:
            continue
        qmin = float(s.min())
        qmed = float(s.median())
        q99 = float(s.quantile(0.99))
        qmax = float(s.max())
        if (q99 > 0 and qmax > q99 * 5.0) or (qmin < 0):
            flagged += 1
            print(
                f"  [!] {col_clean}: n={len(s)}, min={qmin:.4g}, "
                f"median={qmed:.4g}, p99={q99:.4g}, max={qmax:.4g}"
            )
    if flagged == 0:
        print("  No extreme ratio (>5x p99) or negative values detected.")
    else:
        print(f"  Total flagged columns: {flagged}. Please verify these in the source Excel file!")
    print("=" * 60 + "\n")


def find_osta_column(columns: list, explicit_name: str | None, keywords: list) -> str | None:
    if explicit_name is not None:
        exp_clean = str(explicit_name).strip()
        for c in columns:
            if str(c).strip() == exp_clean:
                return c
        return None
    for c in columns:
        c_low = str(c).strip().lower()
        if any(kw in c_low for kw in keywords):
            return c
    return None


def compute_osta_scores(
    X_train_raw: pd.DataFrame,
    X_val_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    age_col: str | None = None,
    weight_col: str | None = None,
):
    """按标准公式 OSTA = (体重kg - 年龄岁) * 0.2 计算，并使用训练集逻辑回归将其映射为概率空间。"""
    cols = list(X_train_raw.columns)
    a_col = find_osta_column(cols, age_col, ["age", "年龄", "岁"])
    w_col = find_osta_column(cols, weight_col, ["weight", "体重", "wt"])

    if a_col is None or w_col is None:
        print(
            f"[Warning] OSTA skipped: could not auto-detect age/weight columns "
            f"(detected age={a_col}, weight={w_col}). "
            f"Please set OSTA_AGE_COL and OSTA_WEIGHT_COL manually in Config."
        )
        return None

    tr_age = pd.to_numeric(X_train_raw[a_col], errors="coerce").astype(float)
    tr_wt = pd.to_numeric(X_train_raw[w_col], errors="coerce").astype(float)
    va_age = pd.to_numeric(X_val_raw[a_col], errors="coerce").astype(float)
    va_wt = pd.to_numeric(X_val_raw[w_col], errors="coerce").astype(float)
    te_age = pd.to_numeric(X_test_raw[a_col], errors="coerce").astype(float)
    te_wt = pd.to_numeric(X_test_raw[w_col], errors="coerce").astype(float)

    # 仅使用训练集中位数填补缺失值，防止数据泄露
    med_age = float(np.nanmedian(tr_age))
    med_wt = float(np.nanmedian(tr_wt))

    osta_tr = ((tr_wt.fillna(med_wt) - tr_age.fillna(med_age)) * 0.2).values.reshape(-1, 1)
    osta_va = ((va_wt.fillna(med_wt) - va_age.fillna(med_age)) * 0.2).values.reshape(-1, 1)
    osta_te = ((te_wt.fillna(med_wt) - te_age.fillna(med_age)) * 0.2).values.reshape(-1, 1)

    print(
        f"[OSTA Benchmark] Using age='{a_col}', weight='{w_col}' | Train OSTA range: "
        f"[{float(np.min(osta_tr)):.2f}, {float(np.max(osta_tr)):.2f}]"
    )
    return {
        "age_col": a_col,
        "weight_col": w_col,
        "train": osta_tr,
        "val": osta_va,
        "test": osta_te,
    }


# ==========================================
# 1. DeLong Test, DCA, Threshold & Stratified Bootstrap CIs
# ==========================================
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        m = i + 1
        while m < n and z[m] == z[i]:
            m += 1
        for k in range(i, m):
            t[k] = 0.5 * (i + m - 1) + 1.0
        i = m
    t2 = np.empty(n, dtype=float)
    t2[j] = t
    return t2


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)

    for r in range(k):
        tx[r, :] = _compute_midrank(predictions_sorted_transposed[r, :m])
        ty[r, :] = _compute_midrank(predictions_sorted_transposed[r, m:])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m

    sx = np.cov(v01)
    sy = np.cov(v10)
    if k == 1:
        sx = np.array([[float(sx)]])
        sy = np.array([[float(sy)]])
    s = sx / m + sy / n
    return aucs, s


def delong_roc_test(y_true: np.ndarray, y_prob_1: np.ndarray, y_prob_2: np.ndarray):
    y_true = np.asarray(y_true).astype(int)
    order = np.argsort(-y_true)
    y_sorted = y_true[order]
    n_pos = int(np.sum(y_sorted == 1))
    n_neg = int(np.sum(y_sorted == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("y_true must contain both positive and negative samples.")

    preds = np.vstack([np.asarray(y_prob_1)[order], np.asarray(y_prob_2)[order]])
    aucs, cov = _fast_delong(preds, n_pos)

    auc1, auc2 = float(aucs[0]), float(aucs[1])
    var_diff = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    if var_diff <= 1e-16:
        return auc1, auc2, 0.0, 1.0

    z_stat = (auc1 - auc2) / np.sqrt(var_diff)
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return auc1, auc2, float(z_stat), p_val


def find_optimal_threshold_youden(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    best_th = float(thresholds[best_idx])
    if not np.isfinite(best_th) or best_th <= 0.0 or best_th >= 1.0:
        return 0.5
    return round(best_th, 4)


def compute_net_benefit(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_total = len(y_true)
    nb = np.zeros_like(thresholds, dtype=float)

    for idx, pt in enumerate(thresholds):
        pred_pos = y_prob >= pt
        tp = np.sum((pred_pos == 1) & (y_true == 1))
        fp = np.sum((pred_pos == 1) & (y_true == 0))
        nb[idx] = (tp / n_total) - (fp / n_total) * (pt / (1.0 - pt))
    return nb


def compute_treat_all_nb(y_true: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    y_true = np.asarray(y_true).astype(int)
    n_total = len(y_true)
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    return (n_pos / n_total) - (n_neg / n_total) * (thresholds / (1.0 - thresholds))


def bootstrap_auc_brier_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    stratified: bool = True,
):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)

    point_auc = float(roc_auc_score(y_true, y_prob))
    point_brier = float(brier_score_loss(y_true, y_prob))

    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    n_total = len(y_true)

    boot_aucs = np.empty(n_boot, dtype=float)
    boot_briers = np.empty(n_boot, dtype=float)

    valid = 0
    attempts = 0
    max_attempts = n_boot * 10
    while valid < n_boot and attempts < max_attempts:
        attempts += 1
        if stratified and n_pos > 0 and n_neg > 0:
            b_pos = rng.choice(pos_idx, size=n_pos, replace=True)
            b_neg = rng.choice(neg_idx, size=n_neg, replace=True)
            idx = np.concatenate([b_pos, b_neg])
        else:
            idx = rng.integers(0, n_total, size=n_total)

        y_b = y_true[idx]
        p_b = y_prob[idx]
        if len(np.unique(y_b)) < 2:
            continue

        boot_aucs[valid] = roc_auc_score(y_b, p_b)
        boot_briers[valid] = brier_score_loss(y_b, p_b)
        valid += 1

    if valid == 0:
        auc_low, auc_high = point_auc, point_auc
        brier_low, brier_high = point_brier, point_brier
    else:
        auc_low, auc_high = np.percentile(boot_aucs[:valid], [2.5, 97.5])
        brier_low, brier_high = np.percentile(boot_briers[:valid], [2.5, 97.5])

    return {
        "auc": point_auc,
        "auc_ci95": (float(auc_low), float(auc_high)),
        "brier": point_brier,
        "brier_ci95": (float(brier_low), float(brier_high)),
    }


def format_est_ci(est: float, ci: tuple, digits: int = 4) -> str:
    return f"{est:.{digits}f} ({ci[0]:.{digits}f}-{ci[1]:.{digits}f})"


# ==========================================
# 2. Probability Calibrator (Platt / Isotonic)
# ==========================================
class FoldProbabilityCalibrator:
    def __init__(self, method: str = "platt", eps: float = 1e-6, min_isotonic_samples: int = 150):
        method = method.lower()
        if method not in {"platt", "isotonic"}:
            raise ValueError("method must be 'platt' or 'isotonic'")
        self.requested_method = method
        self.method = method
        self.eps = eps
        self.min_isotonic_samples = min_isotonic_samples
        self.calibrator = None

    def _to_clipped_prob(self, probs: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(probs, dtype=float), self.eps, 1.0 - self.eps)

    def fit(self, y_true: np.ndarray, raw_probs: np.ndarray):
        y_true = np.asarray(y_true).astype(int)
        p = self._to_clipped_prob(raw_probs)

        if self.requested_method == "isotonic" and len(y_true) < self.min_isotonic_samples:
            self.method = "platt"
        else:
            self.method = self.requested_method

        if self.method == "platt":
            z = logit(p).reshape(-1, 1)
            self.calibrator = LogisticRegression(C=1e4, solver="lbfgs")
            self.calibrator.fit(z, y_true)
        else:
            self.calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self.calibrator.fit(p, y_true)
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        p = self._to_clipped_prob(raw_probs)
        if self.method == "platt":
            z = logit(p).reshape(-1, 1)
            return self.calibrator.predict_proba(z)[:, 1]
        return self.calibrator.predict(p)


# ==========================================
# 3. Correlation, VIF & LASSO Feature Selection Helpers
# ==========================================
def filter_high_correlation(X_tr_df: pd.DataFrame, threshold: float = 0.85):
    if X_tr_df.shape[1] <= 1:
        return X_tr_df.columns.tolist(), []

    corr_mat = X_tr_df.corr().abs()
    upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))

    to_drop = set()
    mean_corr = corr_mat.mean(axis=0)

    for col in upper.columns:
        high_corr_partners = upper.index[upper[col] > threshold].tolist()
        for partner in high_corr_partners:
            if col in to_drop or partner in to_drop:
                continue
            drop_col = col if mean_corr[col] >= mean_corr[partner] else partner
            to_drop.add(drop_col)

    kept = [c for c in X_tr_df.columns if c not in to_drop]
    return kept, sorted(to_drop)


def compute_vif_table(X_scaled: np.ndarray, col_names: list) -> pd.DataFrame:
    rows = []
    n_cols = len(col_names)
    if n_cols == 0:
        return pd.DataFrame(columns=["Feature", "VIF"])
    if n_cols == 1:
        return pd.DataFrame([{"Feature": col_names[0], "VIF": 1.0}])

    col_stds = np.std(X_scaled, axis=0)
    for j, name in enumerate(col_names):
        if col_stds[j] < 1e-12:
            vif_val = float("inf")
        else:
            try:
                vif_val = float(variance_inflation_factor(X_scaled, j))
            except Exception:
                vif_val = float("nan")
        rows.append({"Feature": name, "VIF": vif_val})

    return pd.DataFrame(rows).sort_values(by="VIF", ascending=False).reset_index(drop=True)


def filter_high_vif_with_trace(
    X_tr_scaled: np.ndarray,
    col_names: list,
    vif_threshold: float = 10.0,
    max_drops: int = 20,
):
    initial_df = compute_vif_table(X_tr_scaled, col_names).rename(columns={"VIF": "Initial_VIF"})
    kept_idx = list(range(len(col_names)))
    dropped_records = {}

    for step in range(1, max_drops + 1):
        if len(kept_idx) <= 2:
            break

        sub_mat = X_tr_scaled[:, kept_idx]
        col_stds = np.std(sub_mat, axis=0)

        if np.any(col_stds < 1e-12):
            zero_pos = int(np.argmin(col_stds))
            drop_global_idx = kept_idx.pop(zero_pos)
            feat_name = col_names[drop_global_idx]
            dropped_records[feat_name] = {
                "VIF_At_Removal": float("inf"),
                "Removal_Step": step,
                "Status": "Dropped (Zero/Near-Zero Variance)",
            }
            continue

        try:
            vifs = [float(variance_inflation_factor(sub_mat, j)) for j in range(sub_mat.shape[1])]
        except Exception:
            break

        max_pos = int(np.argmax(vifs))
        max_vif_val = float(vifs[max_pos])

        if np.isnan(max_vif_val) or np.isinf(max_vif_val) or max_vif_val > vif_threshold:
            drop_global_idx = kept_idx.pop(max_pos)
            feat_name = col_names[drop_global_idx]
            dropped_records[feat_name] = {
                "VIF_At_Removal": max_vif_val,
                "Removal_Step": step,
                "Status": f"Dropped (VIF > {vif_threshold})",
            }
        else:
            break

    kept_names = [col_names[i] for i in kept_idx]
    final_vif_map = {}
    if len(kept_idx) > 0:
        final_df = compute_vif_table(X_tr_scaled[:, kept_idx], kept_names)
        final_vif_map = dict(zip(final_df["Feature"], final_df["VIF"]))

    summary_rows = []
    initial_vif_map = dict(zip(initial_df["Feature"], initial_df["Initial_VIF"]))
    for name in col_names:
        if name in dropped_records:
            rec = dropped_records[name]
            summary_rows.append({
                "Feature": name,
                "Initial_VIF": round(initial_vif_map.get(name, np.nan), 4),
                "Final_VIF": np.nan,
                "VIF_At_Removal": round(rec["VIF_At_Removal"], 4),
                "Removal_Step": rec["Removal_Step"],
                "Status": rec["Status"],
            })
        else:
            summary_rows.append({
                "Feature": name,
                "Initial_VIF": round(initial_vif_map.get(name, np.nan), 4),
                "Final_VIF": round(final_vif_map.get(name, np.nan), 4),
                "VIF_At_Removal": np.nan,
                "Removal_Step": np.nan,
                "Status": "Retained",
            })

    vif_summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(by=["Status", "Initial_VIF"], ascending=[True, False])
        .reset_index(drop=True)
    )
    dropped_vif_pairs = [
        (r["Feature"], r["VIF_At_Removal"])
        for _, r in vif_summary_df.iterrows()
        if str(r["Status"]).startswith("Dropped")
    ]
    return kept_idx, kept_names, dropped_vif_pairs, vif_summary_df


def select_features_lasso(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    feat_names: list,
    coef_eps: float = 1e-3,
    c_min: float = 1e-3,
    c_max: float = 5.0,
    c_steps: int = 30,
    use_1se_rule: bool = True,
    max_features: int | None = 8,
    seed: int = 42,
):
    c_grid = np.logspace(np.log10(c_min), np.log10(c_max), c_steps)
    cv_records = []
    path_rows = []

    if X_tr.shape[1] == 0:
        empty_cv = pd.DataFrame(columns=["C", "Mean_CV_AUC", "Std_CV_AUC", "SE_CV_AUC", "NonZero_Count", "Is_Best_C"])
        empty_path = pd.DataFrame(columns=["C"])
        return [], [], {}, {}, empty_cv, empty_path, np.nan

    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    n_splits = inner_cv.get_n_splits()

    best_score = -np.inf
    best_idx_max = 0
    coef_matrix_by_c = []

    for idx_c, c_val in enumerate(c_grid):
        clf_l1 = LogisticRegression(
            penalty="l1",
            C=float(c_val),
            solver="liblinear",
            max_iter=2000,
            random_state=seed,
        )
        scores = cross_val_score(clf_l1, X_tr, y_tr, cv=inner_cv, scoring="roc_auc")
        mean_sc = float(np.mean(scores))
        std_sc = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        se_sc = std_sc / np.sqrt(max(n_splits, 1))

        clf_path = LogisticRegression(
            penalty="l1",
            C=float(c_val),
            solver="liblinear",
            max_iter=2000,
            random_state=seed,
        )
        clf_path.fit(X_tr, y_tr)
        path_coefs = clf_path.coef_.ravel()
        coef_matrix_by_c.append(path_coefs)
        nz_cnt = int(np.sum(np.abs(path_coefs) > coef_eps))

        cv_records.append({
            "C": float(c_val),
            "Mean_CV_AUC": mean_sc,
            "Std_CV_AUC": std_sc,
            "SE_CV_AUC": se_sc,
            "NonZero_Count": nz_cnt,
        })
        path_rows.append({
            "C": float(c_val),
            **{feat_names[i]: float(path_coefs[i]) for i in range(len(feat_names))},
        })

        if mean_sc > best_score:
            best_score = mean_sc
            best_idx_max = idx_c

    selected_c_idx = best_idx_max
    if use_1se_rule:
        se_at_best = cv_records[best_idx_max]["SE_CV_AUC"]
        threshold_auc = best_score - se_at_best
        eligible_1se = [i for i, r in enumerate(cv_records) if r["Mean_CV_AUC"] >= threshold_auc]
        if eligible_1se:
            selected_c_idx = int(min(eligible_1se))

    if max_features is not None and max_features > 0:
        if cv_records[selected_c_idx]["NonZero_Count"] > max_features:
            under_cap = [i for i, r in enumerate(cv_records) if r["NonZero_Count"] <= max_features]
            if under_cap:
                selected_c_idx = int(max(under_cap, key=lambda i: cv_records[i]["Mean_CV_AUC"]))

    best_c = float(c_grid[selected_c_idx])

    for i, rec in enumerate(cv_records):
        rec["Is_Best_C"] = i == selected_c_idx
    lasso_cv_df = pd.DataFrame(cv_records)
    lasso_path_df = pd.DataFrame(path_rows)

    signed_coefs = np.asarray(coef_matrix_by_c[selected_c_idx], dtype=float)
    abs_coefs = np.abs(signed_coefs)

    abs_coef_map = {feat_names[i]: float(abs_coefs[i]) for i in range(len(feat_names))}
    signed_coef_map = {feat_names[i]: float(signed_coefs[i]) for i in range(len(feat_names))}

    selected_idx = [i for i, w in enumerate(abs_coefs) if w > coef_eps]
    if len(selected_idx) == 0:
        print("[Warning] LASSO shrunk all coefficients near zero; retaining highest-|coef| feature as fallback.")
        selected_idx = [int(np.argmax(abs_coefs))]

    selected_idx = sorted(selected_idx, key=lambda i: abs_coefs[i], reverse=True)
    if max_features is not None and max_features > 0 and len(selected_idx) > max_features:
        selected_idx = selected_idx[:max_features]

    selected_names = [feat_names[i] for i in selected_idx]
    return (
        selected_idx,
        selected_names,
        abs_coef_map,
        signed_coef_map,
        lasso_cv_df,
        lasso_path_df,
        best_c,
    )


# ==========================================
# 4. Data Cleaning, Preprocessing, Collinearity/LASSO & Split
# ==========================================
def preprocess_tabular_splits(
    df: pd.DataFrame,
    target_col: str,
    drop_cols: list,
    w_train: int,
    w_val: int,
    w_test: int,
    seed: int = 42,
):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    target_col = str(target_col).strip()

    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    cols_to_drop = [c for c in drop_cols if c in df.columns and c != target_col]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    y_all = df[target_col].astype(int).values
    X_all = df.drop(columns=[target_col]).copy()

    coerced_to_numeric = []
    for c in X_all.columns:
        if not pd.api.types.is_numeric_dtype(X_all[c]):
            cleaned_str = (
                X_all[c]
                .astype(str)
                .str.strip()
                .replace({"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan, "null": np.nan, "/": np.nan, "-": np.nan})
            )
            converted = pd.to_numeric(cleaned_str, errors="coerce")
            non_null_orig = int(cleaned_str.notna().sum())
            if non_null_orig > 0:
                valid_ratio = float(converted.notna().sum()) / non_null_orig
                if valid_ratio >= NUMERIC_COERCE_RATIO:
                    X_all[c] = converted
                    coerced_to_numeric.append(c)

    num_cols = X_all.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_all.columns if c not in num_cols]

    for c in cat_cols:
        X_all[c] = X_all[c].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan})

    total_w = w_train + w_val + w_test
    X_pool, X_test_raw, y_pool, y_test = train_test_split(
        X_all,
        y_all,
        test_size=w_test / total_w,
        stratify=y_all,
        random_state=seed,
    )

    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_pool,
        y_pool,
        test_size=w_val / (w_train + w_val),
        stratify=y_pool,
        random_state=seed,
    )

    # 在截尾/标准化之前提取原始物理量纲的 OSTA 分数
    osta_pack = None
    if USE_OSTA_BENCHMARK:
        osta_pack = compute_osta_scores(
            X_train_raw=X_train_raw,
            X_val_raw=X_val_raw,
            X_test_raw=X_test_raw,
            age_col=OSTA_AGE_COL,
            weight_col=OSTA_WEIGHT_COL,
        )

    X_tr_num = X_train_raw[num_cols].astype(float).copy()
    X_va_num = X_val_raw[num_cols].astype(float).copy()
    X_te_num = X_test_raw[num_cols].astype(float).copy()

    log1p_cols = []
    for col in num_cols:
        s_tr = X_tr_num[col].dropna()
        if len(s_tr) > 0:
            lo = float(np.nanpercentile(s_tr, WINSOR_LOWER * 100))
            hi = float(np.nanpercentile(s_tr, WINSOR_UPPER * 100))
            X_tr_num[col] = X_tr_num[col].clip(lower=lo, upper=hi)
            X_va_num[col] = X_va_num[col].clip(lower=lo, upper=hi)
            X_te_num[col] = X_te_num[col].clip(lower=lo, upper=hi)

            clipped_tr = X_tr_num[col].dropna()
            if len(clipped_tr) > 2 and float(np.nanmin(clipped_tr)) >= 0.0:
                skew_val = float(stats.skew(clipped_tr, nan_policy="omit"))
                if abs(skew_val) >= SKEW_THRESHOLD:
                    log1p_cols.append(col)
                    X_tr_num[col] = np.log1p(np.maximum(X_tr_num[col], 0.0))
                    X_va_num[col] = np.log1p(np.maximum(X_va_num[col], 0.0))
                    X_te_num[col] = np.log1p(np.maximum(X_te_num[col], 0.0))

    dropped_corr = []
    dropped_vif = []
    vif_summary_df = pd.DataFrame(
        columns=["Feature", "Initial_VIF", "Final_VIF", "VIF_At_Removal", "Removal_Step", "Status"]
    )
    n_num_kept = 0

    if len(num_cols) > 0:
        pre_imp = SimpleImputer(strategy="median")
        tr_num_imp_df = pd.DataFrame(pre_imp.fit_transform(X_tr_num), columns=num_cols)

        kept_num_cols = num_cols.copy()
        if USE_CORR_FILTER:
            kept_num_cols, dropped_corr = filter_high_correlation(
                tr_num_imp_df[kept_num_cols], threshold=CORR_THRESHOLD
            )

        if USE_VIF_FILTER and len(kept_num_cols) > 0:
            pre_scaler = StandardScaler()
            tr_vif_scaled = pre_scaler.fit_transform(tr_num_imp_df[kept_num_cols].values)
            _, kept_num_cols, dropped_vif, vif_summary_df = filter_high_vif_with_trace(
                tr_vif_scaled,
                kept_num_cols,
                vif_threshold=VIF_THRESHOLD,
                max_drops=MAX_VIF_DROPS,
            )

        final_num_imputer = SimpleImputer(strategy="median")
        final_num_scaler = StandardScaler()

        X_tr_num_final = final_num_scaler.fit_transform(
            final_num_imputer.fit_transform(X_tr_num[kept_num_cols])
        )
        X_va_num_final = final_num_scaler.transform(
            final_num_imputer.transform(X_va_num[kept_num_cols])
        )
        X_te_num_final = final_num_scaler.transform(
            final_num_imputer.transform(X_te_num[kept_num_cols])
        )

        if USE_PRE_LASSO_MINMAX_NUM_ONLY and X_tr_num_final.shape[1] > 0:
            num_minmax = MinMaxScaler(feature_range=(0.0, 1.0))
            X_tr_num_final = num_minmax.fit_transform(X_tr_num_final)
            X_va_num_final = num_minmax.transform(X_va_num_final)
            X_te_num_final = num_minmax.transform(X_te_num_final)

        n_num_kept = len(kept_num_cols)
        num_feat_names = [str(c) for c in kept_num_cols]
    else:
        X_tr_num_final = np.empty((len(X_train_raw), 0), dtype=float)
        X_va_num_final = np.empty((len(X_val_raw), 0), dtype=float)
        X_te_num_final = np.empty((len(X_test_raw), 0), dtype=float)
        num_feat_names = []

    if len(cat_cols) > 0:
        cat_imputer = SimpleImputer(strategy="constant", fill_value="Missing")
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

        X_tr_cat_enc = ohe.fit_transform(cat_imputer.fit_transform(X_train_raw[cat_cols]))
        X_va_cat_enc = ohe.transform(cat_imputer.transform(X_val_raw[cat_cols]))
        X_te_cat_enc = ohe.transform(cat_imputer.transform(X_test_raw[cat_cols]))
        cat_feat_names = [str(name) for name in ohe.get_feature_names_out(cat_cols)]
    else:
        X_tr_cat_enc = np.empty((len(X_train_raw), 0), dtype=float)
        X_va_cat_enc = np.empty((len(X_val_raw), 0), dtype=float)
        X_te_cat_enc = np.empty((len(X_test_raw), 0), dtype=float)
        cat_feat_names = []

    X_tr_combined = np.hstack([X_tr_num_final, X_tr_cat_enc]).astype(float)
    X_va_combined = np.hstack([X_va_num_final, X_va_cat_enc]).astype(float)
    X_te_combined = np.hstack([X_te_num_final, X_te_cat_enc]).astype(float)
    combined_names = num_feat_names + cat_feat_names

    lasso_coef_map = {n: 1.0 for n in combined_names}
    lasso_signed_map = {n: 0.0 for n in combined_names}
    lasso_cv_df = pd.DataFrame(columns=["C", "Mean_CV_AUC", "Std_CV_AUC", "SE_CV_AUC", "NonZero_Count", "Is_Best_C"])
    lasso_path_df = pd.DataFrame(columns=["C"] + combined_names)
    best_lasso_c = np.nan

    if USE_LASSO_SELECTION and len(combined_names) > 0:
        (
            sel_idx,
            selected_names,
            lasso_coef_map,
            lasso_signed_map,
            lasso_cv_df,
            lasso_path_df,
            best_lasso_c,
        ) = select_features_lasso(
            X_tr=X_tr_combined,
            y_tr=y_train,
            feat_names=combined_names,
            coef_eps=LASSO_COEF_EPS,
            c_min=LASSO_C_MIN,
            c_max=LASSO_C_MAX,
            c_steps=LASSO_C_STEPS,
            use_1se_rule=LASSO_USE_1SE_RULE,
            max_features=MAX_LASSO_FEATURES,
            seed=seed,
        )
        X_train_lasso = X_tr_combined[:, sel_idx]
        X_val_lasso = X_va_combined[:, sel_idx]
        X_test_lasso = X_te_combined[:, sel_idx]
        lasso_feature_names = selected_names
    else:
        X_train_lasso = X_tr_combined
        X_val_lasso = X_va_combined
        X_test_lasso = X_te_combined
        lasso_feature_names = combined_names

    preprocess_info = {
        "coerced_to_numeric": coerced_to_numeric,
        "dropped_corr": dropped_corr,
        "dropped_vif": dropped_vif,
        "vif_table": vif_summary_df,
        "log1p_cols": log1p_cols,
        "n_num_kept": n_num_kept,
        "n_selected_features": len(lasso_feature_names),
        "lasso_coefs": lasso_coef_map,
        "lasso_signed_coefs": lasso_signed_map,
        "lasso_cv_df": lasso_cv_df,
        "lasso_path_df": lasso_path_df,
        "lasso_best_c": best_lasso_c,
        "osta_pack": osta_pack,
        "all_pre_lasso_features": combined_names,
        "X_train_all_pre_lasso": X_tr_combined,
        "X_val_all_pre_lasso": X_va_combined,
        "X_test_all_pre_lasso": X_te_combined,
    }
    return (
        X_train_lasso,
        X_val_lasso,
        X_test_lasso,
        y_train,
        y_val,
        y_test,
        lasso_feature_names,
        preprocess_info,
    )


excel_path = r"C:\Users\cnn17\Desktop\01\11.xlsx"
target_col = "target"

df_raw = load_excel_auto_engine(excel_path)
audit_raw_data(df_raw, target_col=target_col, drop_cols=DROP_COLS)

(
    X_train_lasso,
    X_val_lasso,
    X_test_lasso,
    y_train,
    y_val,
    y_test,
    feature_names,
    prep_info,
) = preprocess_tabular_splits(
    df=df_raw,
    target_col=target_col,
    drop_cols=DROP_COLS,
    w_train=W_TRAIN,
    w_val=W_VAL,
    w_test=W_TEST,
    seed=42,
)

lasso_selected_features = list(feature_names)

print(
    f"Split ({W_TRAIN}:{W_VAL}:{W_TEST}) -> Train: {len(y_train)} (pos={int(np.sum(y_train==1))}), "
    f"Val: {len(y_val)} (pos={int(np.sum(y_val==1))}), "
    f"Test: {len(y_test)} (pos={int(np.sum(y_test==1))}) | "
    f"Coerced numeric: {prep_info['coerced_to_numeric']} | "
    f"Dropped corr: {prep_info['dropped_corr']} | "
    f"Dropped VIF: {[c for c, _ in prep_info['dropped_vif']]} | "
    f"Best C: {prep_info['lasso_best_c']:.4g} | "
    f"LASSO features ({len(lasso_selected_features)}): {lasso_selected_features}"
)


# ==========================================
# 5. Seven Classical ML Models + OSTA Benchmark
# ==========================================
ml_factories = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=42),
    "Extra Trees": lambda: ExtraTreesClassifier(n_estimators=200, random_state=42),
    "Support Vector Machine": lambda: SVC(kernel="rbf", probability=True, random_state=42),
    "K-Nearest Neighbors": lambda: KNeighborsClassifier(n_neighbors=7),
    "Decision Tree": lambda: DecisionTreeClassifier(max_depth=6, random_state=42),
}

ml_model_names = list(ml_factories.keys())
all_eval_names = list(ml_model_names)

test_probs_raw = {}
test_probs_cal = {}
fitted_ml_models = {}
model_feature_names = {}
model_X_train = {}
model_X_test = {}
optimal_thresholds = {}
used_cal_methods = {}

for name, factory in ml_factories.items():
    x_tr_m = X_train_lasso
    x_va_m = X_val_lasso
    x_te_m = X_test_lasso
    f_names_m = lasso_selected_features

    model = factory()
    model.fit(x_tr_m, y_train)
    fitted_ml_models[name] = model
    model_feature_names[name] = f_names_m
    model_X_train[name] = x_tr_m
    model_X_test[name] = x_te_m

    val_raw = model.predict_proba(x_va_m)[:, 1]
    t_raw = model.predict_proba(x_te_m)[:, 1]

    calibrator = FoldProbabilityCalibrator(
        method=CALIBRATION_METHOD,
        min_isotonic_samples=MIN_SAMPLES_FOR_ISOTONIC,
    ).fit(y_val, val_raw)
    val_cal = calibrator.predict(val_raw)
    t_cal = calibrator.predict(t_raw)

    used_cal_methods[name] = calibrator.method
    optimal_thresholds[name] = (
        find_optimal_threshold_youden(y_val, val_cal) if USE_VAL_OPTIMAL_THRESHOLD else 0.5
    )

    test_probs_raw[name] = t_raw
    test_probs_cal[name] = t_cal

# 加入 OSTA 单变量基准模型（用训练集拟合单变量 LR 将 OSTA 映射到概率空间，再用验证集 Platt 校准）
osta_pack = prep_info.get("osta_pack")
if osta_pack is not None:
    osta_name = "OSTA"
    osta_lr = LogisticRegression(solver="lbfgs")
    osta_lr.fit(osta_pack["train"], y_train)

    val_raw_osta = osta_lr.predict_proba(osta_pack["val"])[:, 1]
    t_raw_osta = osta_lr.predict_proba(osta_pack["test"])[:, 1]

    cal_osta = FoldProbabilityCalibrator(
        method=CALIBRATION_METHOD,
        min_isotonic_samples=MIN_SAMPLES_FOR_ISOTONIC,
    ).fit(y_val, val_raw_osta)
    val_cal_osta = cal_osta.predict(val_raw_osta)
    t_cal_osta = cal_osta.predict(t_raw_osta)

    used_cal_methods[osta_name] = cal_osta.method
    optimal_thresholds[osta_name] = (
        find_optimal_threshold_youden(y_val, val_cal_osta) if USE_VAL_OPTIMAL_THRESHOLD else 0.5
    )
    test_probs_raw[osta_name] = t_raw_osta
    test_probs_cal[osta_name] = t_cal_osta
    all_eval_names.append(osta_name)


# ==========================================
# 6. Test Set Bootstrap 95% CIs, DeLong, SHAP & Export
# ==========================================
def normalize_shap_2d(shap_raw, n_samples: int, n_features: int) -> np.ndarray:
    if isinstance(shap_raw, list):
        arr = np.asarray(shap_raw[-1])
    else:
        arr = np.asarray(shap_raw)

    if arr.ndim == 3:
        arr = arr[:, :, -1]
    elif arr.ndim == 1:
        arr = arr.reshape(n_samples, n_features)
    return arr


ci_rows = []
ci_store = {}

for idx, name in enumerate(all_eval_names):
    raw_stats = bootstrap_auc_brier_ci(
        y_test, test_probs_raw[name], n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED + idx * 10
    )
    cal_stats = bootstrap_auc_brier_ci(
        y_test, test_probs_cal[name], n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED + idx * 10 + 1
    )
    ci_store[name] = {"raw": raw_stats, "cal": cal_stats}

    p_cal = test_probs_cal[name]
    th_opt = optimal_thresholds[name]
    y_pred_opt = (p_cal >= th_opt).astype(int)
    y_pred_05 = (p_cal >= 0.5).astype(int)

    ci_rows.append({
        "Model": name,
        "Model_Abbr": get_model_abbr(name),
        "Calibration Method": used_cal_methods[name].title(),
        "Val Optimal Threshold": th_opt,
        "Test Raw AUC (95% CI)": format_est_ci(raw_stats["auc"], raw_stats["auc_ci95"]),
        "Test Cal AUC (95% CI)": format_est_ci(cal_stats["auc"], cal_stats["auc_ci95"]),
        "Test Raw Brier (95% CI)": format_est_ci(raw_stats["brier"], raw_stats["brier_ci95"]),
        "Test Cal Brier (95% CI)": format_est_ci(cal_stats["brier"], cal_stats["brier_ci95"]),
        "Test Cal Acc (Opt Th)": round(float(accuracy_score(y_test, y_pred_opt)), 4),
        "Test Cal F1 (Opt Th)": round(float(f1_score(y_test, y_pred_opt, zero_division=0)), 4),
        "Test Cal Acc (0.5 Th)": round(float(accuracy_score(y_test, y_pred_05)), 4),
        "Test Cal F1 (0.5 Th)": round(float(f1_score(y_test, y_pred_05, zero_division=0)), 4),
    })

ci_df = pd.DataFrame(ci_rows)

delong_rows = []
raw_pvals = []
for i in range(len(all_eval_names)):
    for j in range(i + 1, len(all_eval_names)):
        m1, m2 = all_eval_names[i], all_eval_names[j]
        auc1, auc2, z_val, p_val = delong_roc_test(
            y_test, test_probs_cal[m1], test_probs_cal[m2]
        )
        raw_pvals.append(p_val)
        delong_rows.append({
            "Model 1": m1,
            "Model 2": m2,
            "AUC 1": round(auc1, 4),
            "AUC 2": round(auc2, 4),
            "Delta AUC": round(auc1 - auc2, 4),
            "Z-stat": round(z_val, 3),
            "Raw p": round(p_val, 4),
        })

_, p_holm, _, _ = multipletests(raw_pvals, alpha=0.05, method="holm")
_, p_bh, _, _ = multipletests(raw_pvals, alpha=0.05, method="fdr_bh")
for idx, row in enumerate(delong_rows):
    row["Holm p"] = round(float(p_holm[idx]), 4)
    row["BH (FDR) p"] = round(float(p_bh[idx]), 4)
delong_df = pd.DataFrame(delong_rows)

lasso_summary_df = (
    pd.DataFrame([
        {
            "Feature": name,
            "LASSO_Coef": prep_info["lasso_signed_coefs"].get(name, np.nan),
            "LASSO_|Coef|": prep_info["lasso_coefs"].get(name, np.nan),
            "Selected": name in lasso_selected_features,
        }
        for name in prep_info["lasso_coefs"]
    ])
    .sort_values(by="LASSO_|Coef|", ascending=False)
    .reset_index(drop=True)
)


# ==========================================
# 7. White-Background, Gridless .TIFF Plots (600 DPI) & SHAP Calculation
# ==========================================
os.makedirs(OUTPUT_FIG_DIR, exist_ok=True)

plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["figure.facecolor"] = "white"


def style_clean_ax(ax):
    ax.set_facecolor("white")
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_fig_tiff(fig, base_name: str, tiff_dpi: int = TIFF_DPI):
    fig.patch.set_facecolor("white")
    tiff_path = os.path.join(OUTPUT_FIG_DIR, f"{base_name}.tiff")
    try:
        fig.savefig(
            tiff_path,
            format="tiff",
            dpi=tiff_dpi,
            facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"},
        )
    except TypeError:
        fig.savefig(
            tiff_path,
            format="tiff",
            dpi=tiff_dpi,
            facecolor="white",
        )


def compute_model_shap_2d(
    model,
    model_name: str,
    X_train_bg: np.ndarray,
    X_eval: np.ndarray,
    n_features: int,
    max_eval_samples: int = SHAP_MAX_EVAL_SAMPLES,
    bg_samples: int = SHAP_BG_SAMPLES,
):
    if n_features == 0 or len(X_eval) == 0:
        empty_sv = np.zeros((len(X_eval), n_features), dtype=float)
        return empty_sv, X_eval[:0]

    x_eval_sub = X_eval[: min(max_eval_samples, len(X_eval))]
    bg_sub = shap.sample(X_train_bg, min(bg_samples, len(X_train_bg)), random_state=42)

    try:
        if isinstance(model, (RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, DecisionTreeClassifier)):
            raw_sv = shap.TreeExplainer(model).shap_values(x_eval_sub)
            return normalize_shap_2d(raw_sv, len(x_eval_sub), n_features), x_eval_sub

        if isinstance(model, LogisticRegression):
            explainer = shap.LinearExplainer(model, bg_sub)
            raw_sv = explainer.shap_values(x_eval_sub)
            return normalize_shap_2d(raw_sv, len(x_eval_sub), n_features), x_eval_sub

        explainer = shap.KernelExplainer(lambda d: model.predict_proba(d)[:, 1], bg_sub)
        raw_sv = explainer.shap_values(x_eval_sub, nsamples=100)
        return normalize_shap_2d(raw_sv, len(x_eval_sub), n_features), x_eval_sub
    except Exception as exc:
        print(f"[Warning] SHAP skipped for {model_name}: {exc}", flush=True)
        return np.zeros((len(x_eval_sub), n_features), dtype=float), x_eval_sub


shap_features = list(lasso_selected_features)

all_shap_abs_dict = {}
shap_values_dict = {}
shap_eval_X_dict = {}

for name in ml_model_names:
    f_names_m = model_feature_names[name]
    sv_2d, x_eval_used = compute_model_shap_2d(
        fitted_ml_models[name],
        name,
        model_X_train[name],
        model_X_test[name],
        len(f_names_m),
    )

    feat_to_col = {fn: idx for idx, fn in enumerate(f_names_m)}
    aligned_sv = np.zeros((len(x_eval_used), len(shap_features)), dtype=float)
    aligned_x = np.zeros((len(x_eval_used), len(shap_features)), dtype=float)
    for col_out, fn in enumerate(shap_features):
        if fn in feat_to_col and len(x_eval_used) > 0:
            col_in = feat_to_col[fn]
            aligned_sv[:, col_out] = sv_2d[:, col_in]
            aligned_x[:, col_out] = x_eval_used[:, col_in]

    shap_values_dict[name] = aligned_sv
    shap_eval_X_dict[name] = aligned_x
    model_feature_names[name] = shap_features
    all_shap_abs_dict[name] = np.abs(aligned_sv).mean(axis=0) if len(aligned_sv) > 0 else np.zeros(len(shap_features))

shap_matrix_df = pd.DataFrame(all_shap_abs_dict, index=shap_features)
shap_matrix_df["Mean_Across_Models"] = shap_matrix_df.mean(axis=1)
ordered_shap_features = list(shap_features)
shap_matrix_df = shap_matrix_df.loc[ordered_shap_features]

rf_shap_df = (
    pd.DataFrame({
        "Feature": shap_matrix_df.index,
        "Test Mean_|SHAP|": shap_matrix_df["Random Forest"].values,
    })
    .sort_values(by="Test Mean_|SHAP|", ascending=False)
    .assign(Rank=lambda d: np.arange(1, len(d) + 1))
    .loc[:, ["Rank", "Feature", "Test Mean_|SHAP|"]]
    .reset_index(drop=True)
)

gb_shap_df = (
    pd.DataFrame({
        "Feature": shap_matrix_df.index,
        "Test Mean_|SHAP|": shap_matrix_df["Gradient Boosting"].values,
    })
    .sort_values(by="Test Mean_|SHAP|", ascending=False)
    .assign(Rank=lambda d: np.arange(1, len(d) + 1))
    .loc[:, ["Rank", "Feature", "Test Mean_|SHAP|"]]
    .reset_index(drop=True)
)

with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
    ci_df.to_excel(writer, sheet_name="Test_Metrics_95CI", index=False)
    delong_df.to_excel(writer, sheet_name="DeLong_Tests", index=False)
    rf_shap_df.to_excel(writer, sheet_name="SHAP_Random_Forest", index=False)
    gb_shap_df.to_excel(writer, sheet_name="SHAP_Gradient_Boosting", index=False)
    lasso_summary_df.to_excel(writer, sheet_name="LASSO_Selection", index=False)
    prep_info["lasso_cv_df"].to_excel(writer, sheet_name="LASSO_CV_Path", index=False)
    prep_info["lasso_path_df"].to_excel(writer, sheet_name="LASSO_Coef_Path", index=False)
    prep_info["vif_table"].to_excel(writer, sheet_name="VIF_Analysis", index=False)

print(f"\nExported results to {OUTPUT_XLSX}")


def save_multi_model_shap_beeswarm_tiff(
    model_names: list,
    sv_dict: dict,
    x_eval_dict: dict,
    feat_names_dict: dict,
    ordered_features: list,
    title: str = "SHAP Beeswarm Summary Across 7 ML Models (Test Set)",
    base_name: str = BEESWARM_COMBINED_BASE,
):
    n_mods = len(model_names)
    if n_mods == 0:
        return

    unified_raw_feats = list(ordered_features) if ordered_features else []
    if not unified_raw_feats:
        for m_name in model_names:
            for fn in feat_names_dict.get(m_name, []):
                if fn not in unified_raw_feats:
                    unified_raw_feats.append(fn)

    k_disp = len(unified_raw_feats)
    if k_disp == 0:
        return
    top_raw_feats = unified_raw_feats
    top_clean_feats = [clean_feature_label(f) for f in top_raw_feats]

    aligned_data_by_model = {}
    global_max_abs_shap = 0.0

    for name in model_names:
        sv = sv_dict.get(name)
        x_eval = x_eval_dict.get(name)
        m_feats = feat_names_dict.get(name, [])

        if sv is None or x_eval is None or sv.size == 0 or len(m_feats) == 0 or np.allclose(sv, 0.0):
            aligned_data_by_model[name] = None
            continue

        n_samples_m = sv.shape[0]
        feat_to_col = {fn: c_i for c_i, fn in enumerate(m_feats)}

        aligned_sv = np.zeros((n_samples_m, k_disp), dtype=float)
        aligned_x = np.zeros((n_samples_m, k_disp), dtype=float)

        for r_i, raw_fn in enumerate(top_raw_feats):
            if raw_fn in feat_to_col:
                c_i = feat_to_col[raw_fn]
                aligned_sv[:, r_i] = sv[:, c_i]
                aligned_x[:, r_i] = x_eval[:, c_i]

        aligned_data_by_model[name] = (aligned_sv, aligned_x)
        if np.size(aligned_sv) > 0:
            local_max = float(np.nanmax(np.abs(aligned_sv)))
            if np.isfinite(local_max) and local_max > global_max_abs_shap:
                global_max_abs_shap = local_max

    x_lim_abs = max(0.02, global_max_abs_shap * 1.05)

    ncols = 4 if n_mods >= 5 else min(n_mods, 2)
    nrows = int(np.ceil(n_mods / ncols))
    sub_h = max(3.9, 0.42 * k_disp + 1.0)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(4.9 * ncols, sub_h * nrows + 0.85),
    )
    fig.patch.set_facecolor("white")

    axes_flat = np.atleast_1d(axes).ravel()

    for idx, name in enumerate(model_names):
        ax = axes_flat[idx]
        style_clean_ax(ax)

        abbr = get_model_abbr(name)
        pack = aligned_data_by_model.get(name)
        if pack is None:
            ax.text(0.5, 0.5, f"{abbr}\nNo valid SHAP values", ha="center", va="center", fontsize=8.5)
            ax.set_title(abbr, fontsize=9.0, pad=6)
            ax.set_xlim(-x_lim_abs, x_lim_abs)
            continue

        aligned_sv, aligned_x = pack
        explanation = shap.Explanation(
            values=aligned_sv,
            data=aligned_x,
            feature_names=top_clean_feats,
        )
        plt.sca(ax)
        shap.plots.beeswarm(
            explanation,
            max_display=k_disp,
            order=np.arange(k_disp),
            show=False,
            color_bar=False,
            plot_size=None,
        )
        style_clean_ax(ax)
        ax.set_xlim(-x_lim_abs, x_lim_abs)
        ax.set_title(abbr, fontsize=8.8, pad=6)
        ax.tick_params(axis="both", labelsize=7.5)
        ax.set_xlabel("SHAP value (impact on model output)", fontsize=7.8)

    for j in range(n_mods, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(title, fontsize=12, y=0.99)
    fig.subplots_adjust(
        left=0.06,
        right=0.98,
        top=0.91,
        bottom=0.16,
        wspace=0.38,
        hspace=0.45,
    )

    cbar_ax = fig.add_axes([0.25, 0.055, 0.50, 0.022])
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    cmap_obj = plt.get_cmap("coolwarm")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap_obj)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Low", "High"])
    cbar.ax.tick_params(labelsize=8.2, length=0)
    cbar.outline.set_visible(False)
    cbar.set_label("Normalized Feature Value", fontsize=8.5, labelpad=2)

    save_fig_tiff(fig, base_name)
    plt.close(fig)
    gc.collect()


def save_lasso_cv_path_tiff(
    lasso_cv_df: pd.DataFrame,
    best_c: float,
    title: str,
    base_name: str = "lasso_cv_auc_path",
):
    if lasso_cv_df.empty or lasso_cv_df["Mean_CV_AUC"].isna().all():
        return

    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    fig.patch.set_facecolor("white")
    style_clean_ax(ax)

    c_vals = lasso_cv_df["C"].values
    mean_auc = lasso_cv_df["Mean_CV_AUC"].values
    std_auc = lasso_cv_df["Std_CV_AUC"].values

    ax.plot(c_vals, mean_auc, marker="o", markersize=4.5, linewidth=2.0, color="#1F4E78", label="5-Fold CV ROC-AUC")
    ax.fill_between(
        c_vals,
        mean_auc - std_auc,
        mean_auc + std_auc,
        color="#1F4E78",
        alpha=0.14,
        label="±1 SD",
    )

    best_mask = lasso_cv_df["Is_Best_C"].values
    if np.any(best_mask):
        best_row = lasso_cv_df.loc[best_mask].iloc[0]
        ax.scatter(
            [best_row["C"]],
            [best_row["Mean_CV_AUC"]],
            color="#C0504D",
            s=65,
            zorder=5,
            label=f"Selected C = {best_c:.4g} (AUC = {best_row['Mean_CV_AUC']:.3f})",
        )

    ax.set_xscale("log")
    ax.set_xlabel("LASSO Regularization Parameter (C, log scale)")
    ax.set_ylabel("Mean Cross-Validation ROC-AUC")
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=False, fontsize=8.2)

    plt.tight_layout()
    save_fig_tiff(fig, base_name)
    plt.close(fig)


def save_lasso_coefficient_path_tiff(
    lasso_path_df: pd.DataFrame,
    selected_features: list,
    best_c: float,
    title: str,
    base_name: str = "lasso_coefficient_path",
    max_features: int = 15,
):
    if lasso_path_df.empty or "C" not in lasso_path_df.columns:
        return

    feat_cols = [c for c in lasso_path_df.columns if c != "C"]
    if not feat_cols:
        return

    max_abs_by_feat = lasso_path_df[feat_cols].abs().max(axis=0).sort_values(ascending=False)
    top_feats = max_abs_by_feat.head(min(max_features, len(feat_cols))).index.tolist()

    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    fig.patch.set_facecolor("white")
    style_clean_ax(ax)

    c_vals = lasso_path_df["C"].values
    cmap = plt.get_cmap("tab20")

    for idx, feat in enumerate(top_feats):
        is_sel = feat in selected_features
        ax.plot(
            c_vals,
            lasso_path_df[feat].values,
            linewidth=2.1 if is_sel else 1.2,
            linestyle="-" if is_sel else "--",
            alpha=0.95 if is_sel else 0.55,
            color=cmap(idx % 20),
            label=clean_feature_label(feat) if is_sel else None,
        )

    ax.axhline(0.0, color="gray", linewidth=0.9, linestyle=":")
    if np.isfinite(best_c):
        ax.axvline(
            best_c,
            color="#C0504D",
            linewidth=1.3,
            linestyle="--",
            label=f"Selected C ({best_c:.4g})",
        )

    ax.set_xscale("log")
    ax.set_xlabel("LASSO Regularization Parameter (C, log scale)")
    ax.set_ylabel("LASSO Coefficient Weight")
    ax.set_title(title)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", frameon=False, fontsize=7.5)

    plt.tight_layout()
    save_fig_tiff(fig, base_name)
    plt.close(fig)


def save_lasso_coefficients_tiff(
    lasso_df: pd.DataFrame,
    title: str,
    base_name: str = "lasso_feature_coefficients",
    top_k: int | None = None,
    only_selected: bool = True,
):
    if lasso_df.empty:
        return

    df_plot = lasso_df.copy()
    if only_selected and "Selected" in df_plot.columns:
        df_plot = df_plot[df_plot["Selected"]]
    if df_plot.empty:
        df_plot = lasso_df.iloc[:1]

    if top_k is not None:
        df_plot = df_plot.iloc[: min(top_k, len(df_plot))]

    plot_df = df_plot.iloc[::-1]
    clean_labels = [clean_feature_label(f) for f in plot_df["Feature"]]

    fig, ax = plt.subplots(figsize=(7.6, max(3.6, 0.55 * len(plot_df) + 1.8)))
    fig.patch.set_facecolor("white")
    style_clean_ax(ax)

    ax.barh(clean_labels, plot_df["LASSO_|Coef|"], color="#1F4E78", edgecolor="none")
    ax.set_xlabel("LASSO |Coefficient| (Train Set)")
    ax.set_title(title)

    plt.tight_layout()
    save_fig_tiff(fig, base_name)
    plt.close(fig)


def save_multi_model_shap_single_tiff(
    shap_df: pd.DataFrame,
    model_names: list,
    line_colors: list,
    title: str,
    base_name: str = "all_models_shap_importance_combined",
):
    if shap_df.empty or len(model_names) == 0:
        return

    plot_df = shap_df.iloc[::-1]
    feats = [clean_feature_label(f) for f in plot_df.index.tolist()]

    n_feats = len(feats)
    n_mods = len(model_names)
    y_base = np.arange(n_feats, dtype=float)
    bar_h = min(0.82 / max(n_mods, 1), 0.14)

    fig, ax = plt.subplots(figsize=(8.8, max(5.8, 0.65 * n_feats + 1.8)))
    fig.patch.set_facecolor("white")
    style_clean_ax(ax)

    for m_idx, (m_name, color) in enumerate(zip(model_names, line_colors)):
        offset = (m_idx - (n_mods - 1) / 2.0) * bar_h
        vals = plot_df[m_name].values
        ax.barh(
            y_base + offset,
            vals,
            height=bar_h * 0.92,
            color=color,
            edgecolor="none",
            label=get_model_abbr(m_name),
        )

    ax.set_yticks(y_base)
    ax.set_yticklabels(feats, fontsize=8.5)
    ax.set_xlabel("Mean |SHAP value| (Test Set)")
    ax.set_title(title, fontsize=11)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=7,
        frameon=False,
        fontsize=8.2,
    )

    plt.tight_layout()
    save_fig_tiff(fig, base_name)
    plt.close(fig)
    gc.collect()


def save_delong_pairwise_heatmap_tiff(
    model_names: list,
    delong_df: pd.DataFrame,
    p_col: str = "Holm p",
    title: str = "Pairwise DeLong Test Matrix (Delta AUC & Adjusted p-value)",
    base_name: str = "all_models_delong_heatmap",
):
    n_m = len(model_names)
    diff_mat = np.zeros((n_m, n_m), dtype=float)
    pval_mat = np.ones((n_m, n_m), dtype=float)
    name_to_idx = {m: i for i, m in enumerate(model_names)}

    for _, row in delong_df.iterrows():
        m1, m2 = row["Model 1"], row["Model 2"]
        if m1 not in name_to_idx or m2 not in name_to_idx:
            continue
        i, j = name_to_idx[m1], name_to_idx[m2]
        delta = float(row["Delta AUC"])
        p_val = float(row.get(p_col, row.get("Raw p", 1.0)))

        diff_mat[i, j] = delta
        diff_mat[j, i] = -delta
        pval_mat[i, j] = p_val
        pval_mat[j, i] = p_val

    v_abs = max(0.05, float(np.max(np.abs(diff_mat))))

    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    fig.patch.set_facecolor("white")
    style_clean_ax(ax)

    im = ax.imshow(diff_mat, cmap="coolwarm", vmin=-v_abs, vmax=v_abs, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Delta AUC (Row Model - Column Model)", fontsize=9)

    short_labels = [get_model_abbr(m) for m in model_names]
    ax.set_xticks(np.arange(n_m))
    ax.set_yticks(np.arange(n_m))
    ax.set_xticklabels(short_labels, rotation=0, ha="center", fontsize=8.8)
    ax.set_yticklabels(short_labels, fontsize=8.8)

    for i in range(n_m):
        for j in range(n_m):
            if i == j:
                txt = "—"
            else:
                p_v = pval_mat[i, j]
                star = "**" if p_v < 0.01 else ("*" if p_v < 0.05 else "")
                txt = f"{diff_mat[i, j]:+.3f}{star}\n(p={p_v:.3f})"
            ax.text(j, i, txt, ha="center", va="center", color="#111827", fontsize=7.0)

    ax.set_xlabel(f"Comparator Model  (* p<0.05, ** p<0.01; {p_col})", fontsize=9)
    ax.set_ylabel("Reference Model", fontsize=9)
    ax.set_title(title, fontsize=11)

    plt.tight_layout()
    save_fig_tiff(fig, base_name)
    plt.close(fig)
    gc.collect()


def save_combined_roc_tiff(
    model_names: list,
    probs_dict: dict,
    y_true: np.ndarray,
    stats_store: dict,
    line_colors: list,
    title: str,
    base_name: str = "all_models_roc_combined",
    prob_mode_key: str = "cal",
):
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    fig.patch.set_facecolor("white")
    style_clean_ax(ax)

    for name, color in zip(model_names, line_colors):
        fpr, tpr, _ = roc_curve(y_true, probs_dict[name])
        auc_est = stats_store[name][prob_mode_key]["auc"]
        auc_lo, auc_hi = stats_store[name][prob_mode_key]["auc_ci95"]
        abbr = get_model_abbr(name)
        ls = "--" if name == "OSTA" else "-"
        lw = 2.2 if name == "OSTA" else 2.0
        ax.plot(
            fpr,
            tpr,
            linestyle=ls,
            linewidth=lw,
            color=color,
            label=f"{abbr}: {auc_est:.3f} ({auc_lo:.3f}-{auc_hi:.3f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0, label="Reference (AUC = 0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("1 - Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=False, fontsize=8.0)

    plt.tight_layout()
    save_fig_tiff(fig, base_name)
    plt.close(fig)


if USE_LASSO_SELECTION:
    save_lasso_cv_path_tiff(
        lasso_cv_df=prep_info["lasso_cv_df"],
        best_c=prep_info["lasso_best_c"],
        title="LASSO Regularization Path (5-Fold CV ROC-AUC on Train Set)",
        base_name="lasso_cv_auc_path",
    )
    save_lasso_coefficient_path_tiff(
        lasso_path_df=prep_info["lasso_path_df"],
        selected_features=lasso_selected_features,
        best_c=prep_info["lasso_best_c"],
        title="LASSO Coefficient Path Across Regularization C (Train Set)",
        base_name="lasso_coefficient_path",
        max_features=max(9, len(lasso_selected_features)),
    )
    save_lasso_coefficients_tiff(
        lasso_df=lasso_summary_df,
        title="LASSO Feature Selection Magnitudes (Train Set)",
        base_name="lasso_feature_coefficients",
        only_selected=True,
    )

colors_ml = [
    "#1F4E78",
    "#2E8B57",
    "#C0504D",
    "#7030A0",
    "#D97706",
    "#0D9488",
    "#4B5563",
]
colors_eval = colors_ml + (["#111827"] if "OSTA" in all_eval_names else [])

save_multi_model_shap_single_tiff(
    shap_df=shap_matrix_df,
    model_names=ml_model_names,
    line_colors=colors_ml,
    title="SHAP Feature Importance Across 7 ML Models (LASSO Features, Test Set)",
    base_name="all_models_shap_importance_combined",
)
print("Saved combined multi-model SHAP plot: all_models_shap_importance_combined.tiff", flush=True)

save_multi_model_shap_beeswarm_tiff(
    model_names=ml_model_names,
    sv_dict=shap_values_dict,
    x_eval_dict=shap_eval_X_dict,
    feat_names_dict=model_feature_names,
    ordered_features=ordered_shap_features,
    title="SHAP Beeswarm Plots Across 7 ML Models (LASSO Features, Test Set)",
    base_name=BEESWARM_COMBINED_BASE,
)
print(f"Saved combined multi-model SHAP beeswarm plot: {BEESWARM_COMBINED_BASE}.tiff", flush=True)

n_eval_label = "7 ML Models + OSTA" if "OSTA" in all_eval_names else "7 ML Models"

save_delong_pairwise_heatmap_tiff(
    model_names=all_eval_names,
    delong_df=delong_df,
    p_col="Holm p",
    title=f"Pairwise DeLong Test Across {n_eval_label} (Test Set)",
    base_name="all_models_delong_heatmap",
)
print("Saved pairwise DeLong test heatmap: all_models_delong_heatmap.tiff", flush=True)

save_combined_roc_tiff(
    model_names=all_eval_names,
    probs_dict=test_probs_cal,
    y_true=y_test,
    stats_store=ci_store,
    line_colors=colors_eval,
    title=f"ROC Curve Comparison Across {n_eval_label} (Test Set)",
    base_name=ROC_COMBINED_BASE,
    prob_mode_key="cal",
)

fig, ax = plt.subplots(figsize=(7.2, 5.8))
fig.patch.set_facecolor("white")
style_clean_ax(ax)

ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Perfect Calibration")
for name, color in zip(all_eval_names, colors_eval):
    prob_true, prob_pred = calibration_curve(
        y_test, test_probs_cal[name], n_bins=5, strategy="quantile"
    )
    b_est = ci_store[name]["cal"]["brier"]
    b_lo, b_hi = ci_store[name]["cal"]["brier_ci95"]
    abbr = get_model_abbr(name)
    ls = "--" if name == "OSTA" else "-"
    ax.plot(
        prob_pred,
        prob_true,
        marker="o",
        linestyle=ls,
        linewidth=1.9,
        markersize=4.5,
        color=color,
        label=f"{abbr}: Brier {b_est:.3f} ({b_lo:.3f}-{b_hi:.3f})",
    )

ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Observed Fraction of Positives")
ax.set_title(f"Test Set Calibration Curves Across {n_eval_label}")
ax.legend(loc="upper left", frameon=False, fontsize=7.8)

plt.tight_layout()
save_fig_tiff(fig, "test_calibration_curves")
plt.close(fig)

thresholds = np.linspace(0.01, 0.99, 99)
treat_all_nb = compute_treat_all_nb(y_test, thresholds)
treat_none_nb = np.zeros_like(thresholds, dtype=float)

probs_for_dca = test_probs_cal

fig, ax = plt.subplots(figsize=(7.8, 6.0))
fig.patch.set_facecolor("white")
style_clean_ax(ax)

line_styles = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
max_nb_val = max(float(np.max(treat_all_nb)), float(np.max(treat_none_nb)))

for idx, (name, color) in enumerate(zip(all_eval_names, colors_eval)):
    nb_model = compute_net_benefit(y_test, probs_for_dca[name], thresholds)
    max_nb_val = max(max_nb_val, float(np.max(nb_model)))
    abbr = get_model_abbr(name)
    ax.plot(
        thresholds,
        nb_model,
        linestyle=line_styles[idx % len(line_styles)],
        linewidth=2.0,
        color=color,
        label=abbr,
    )

ax.plot(thresholds, treat_all_nb, linestyle="-.", color="black", linewidth=1.2, label="Treat All")
ax.plot(thresholds, treat_none_nb, linestyle=":", color="#6B7280", linewidth=1.2, label="Treat None")

y_lo = max(-0.05, float(np.min(treat_all_nb)) - 0.02)
y_hi = max(0.05, max_nb_val + 0.05)

ax.set_xlim([0.0, 1.0])
ax.set_ylim([y_lo, y_hi])
ax.set_xlabel("Threshold Probability")
ax.set_ylabel("Net Benefit")
ax.set_title(f"Decision Curve Analysis Across {n_eval_label} (Test Set)")
ax.legend(loc="upper right", frameon=False, fontsize=8.0)

plt.tight_layout()
save_fig_tiff(fig, "test_dca_all_models_single")
plt.close(fig)

print("All figures successfully exported in .tiff format (600 DPI).")
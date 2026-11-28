"""
models/evaluation.py — Phần 3: Đánh giá mô hình & Giải thích (XAI)
Bài tập lớn CO3029 — Đề tài 01: Dự báo khách hàng rời bỏ (Telco Customer Churn)

Mọi hàm chỉ yêu cầu mô hình có `predict_proba` (sklearn / imblearn Pipeline).
Các hàm SHAP yêu cầu mô hình là Pipeline của telco_prep: [prepare, encode, model].

Mục lục
    1. Chỉ số & so sánh mô hình
    2. Khoảng tin cậy bootstrap
    3. Calibration
    4. Lift / Cumulative Gains
    5. Chi phí & chọn ngưỡng
    6. Đa cộng tuyến
    7. XAI: SHAP, permutation importance, explain()
    8. Tiện ích hiển thị
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             recall_score, precision_score, confusion_matrix,
                             brier_score_loss, precision_recall_curve, roc_curve)


# =====================================================================
# 1. Chỉ số & so sánh mô hình
# =====================================================================
def get_proba(model, X):
    """Xác suất lớp Churn = 1."""
    return model.predict_proba(X)[:, 1]


def evaluate(y_true, proba, threshold=0.5):
    """Các chỉ số chính tại một ngưỡng quyết định."""
    y_true = np.asarray(y_true)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "PR-AUC baseline": y_true.mean(),
        "F1": f1_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Brier": brier_score_loss(y_true, proba),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "Ngưỡng": threshold,
    }


def compare_models(models, X_test, y_test, threshold=0.5):
    """models: dict {tên: mô hình}. Trả về bảng so sánh, mỗi dòng một mô hình."""
    rows = {n: evaluate(y_test, get_proba(m, X_test), threshold) for n, m in models.items()}
    return pd.DataFrame(rows).T


def plot_curves(models, X_test, y_test, save=None):
    """ROC và Precision-Recall của nhiều mô hình trên cùng hình."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for n, m in models.items():
        p = get_proba(m, X_test)
        fpr, tpr, _ = roc_curve(y_test, p)
        prec, rec, _ = precision_recall_curve(y_test, p)
        ax[0].plot(fpr, tpr, label=f"{n} (AUC = {roc_auc_score(y_test, p):.3f})")
        ax[1].plot(rec, prec, label=f"{n} (AP = {average_precision_score(y_test, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="ngẫu nhiên")
    ax[1].axhline(np.mean(y_test), color="k", ls="--", lw=1,
                  label=f"ngẫu nhiên ({np.mean(y_test):.3f})")
    ax[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="Đường ROC")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Đường Precision-Recall")
    for a in ax:
        a.legend(loc="best")
    fig.tight_layout()
    _save(fig, save)
    return fig


# =====================================================================
# 2. Khoảng tin cậy bootstrap
# =====================================================================
def bootstrap_ci(y_true, proba, metric=roc_auc_score, n_boot=1000, alpha=0.05, seed=42):
    """Giá trị và khoảng tin cậy (1 - alpha) của một chỉ số, bằng bootstrap trên tập test."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    rng = np.random.default_rng(seed)
    n, scores = len(y_true), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():      # mẫu chỉ có một lớp -> bỏ qua
            continue
        scores.append(metric(y_true[idx], proba[idx]))
    lo, hi = np.percentile(scores, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return metric(y_true, proba), lo, hi


def bootstrap_diff(y_true, proba_a, proba_b, metric=roc_auc_score, n_boot=1000, seed=42):
    """Hiệu metric(A) - metric(B) và CI 95%, bootstrap ghép cặp (cùng mẫu cho cả hai mô hình).
    CI không chứa 0 -> khác biệt có ý nghĩa thống kê."""
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    n, diffs = len(y_true), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        diffs.append(metric(y_true[idx], proba_a[idx]) - metric(y_true[idx], proba_b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return np.mean(diffs), lo, hi


# =====================================================================
# 3. Calibration
# =====================================================================
def calibrate(model, X_train, y_train, method="sigmoid", cv=5):
    """Bọc mô hình bằng CalibratedClassifierCV, huấn luyện lại trên tập train (không dùng test).
    method: 'sigmoid' (Platt scaling, mượt) hoặc 'isotonic' (bậc thang, có thể ra xác suất 0/1)."""
    return CalibratedClassifierCV(clone(model), method=method, cv=cv).fit(X_train, y_train)


def calibration_report(models, X_test, y_test, n_bins=10, save=None):
    """Đường reliability + Brier score. Đường càng sát đường chéo -> xác suất càng đáng tin."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="calibrate hoàn hảo")
    briers = {}
    for n, m in models.items():
        p = get_proba(m, X_test)
        frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=n_bins, strategy="quantile")
        briers[n] = brier_score_loss(y_test, p)
        ax.plot(mean_pred, frac_pos, "o-", label=f"{n} (Brier = {briers[n]:.3f})")
    ax.set(xlabel="Xác suất dự báo trung bình", ylabel="Tỷ lệ churn thực tế",
           title="Đường calibration (reliability)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, save)
    return pd.Series(briers, name="Brier"), fig


# =====================================================================
# 4. Lift / Cumulative Gains
# =====================================================================
def gains_table(y_true, proba, n_bins=10):
    """Bảng decile: sắp khách theo xác suất giảm dần, chia n_bins nhóm bằng nhau.
    Lift = tỷ lệ churn của nhóm / tỷ lệ churn chung; Bắt được = % khách churn tích lũy."""
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)})
    d = d.sort_values("p", ascending=False).reset_index(drop=True)
    d["Nhóm"] = np.arange(len(d)) * n_bins // len(d) + 1
    base = d["y"].mean()
    g = d.groupby("Nhóm").agg(**{"Số khách": ("y", "size"), "Số churn": ("y", "sum"),
                                 "Xác suất nhỏ nhất": ("p", "min")})
    g["Tỷ lệ churn"] = g["Số churn"] / g["Số khách"]
    g["Lift"] = g["Tỷ lệ churn"] / base
    g["Top (%)"] = 100 * g["Số khách"].cumsum() / len(d)
    g["Bắt được (%)"] = 100 * g["Số churn"].cumsum() / d["y"].sum()
    g["Lift tích lũy"] = g["Bắt được (%)"] / g["Top (%)"]
    return g


def plot_gains(models, X_test, y_test, save=None):
    """Cumulative Gains: liên hệ top x% khách -> bắt được y% tổng số khách churn."""
    y = np.asarray(y_test)
    fig, ax = plt.subplots(figsize=(6, 6))
    for n, m in models.items():
        order = np.argsort(-get_proba(m, X_test))
        cap = np.concatenate([[0], np.cumsum(y[order]) / y.sum()])
        ax.plot(np.linspace(0, 1, len(cap)), cap, label=n)
    ax.plot([0, y.mean(), 1], [0, 1, 1], "k:", lw=1, label="hoàn hảo")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="ngẫu nhiên")
    for x in (0.1, 0.2, 0.3):
        ax.axvline(x, color="gray", lw=0.5)
    ax.set(xlabel="Tỷ lệ khách được liên hệ (theo xác suất giảm dần)",
           ylabel="Tỷ lệ khách churn bắt được", title="Cumulative Gains")
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save(fig, save)
    return fig


# =====================================================================
# 5. Chi phí & chọn ngưỡng
# =====================================================================
def expected_cost(y_true, proba, threshold, c_fp, c_fn):
    """Mô hình chi phí đơn giản: FP tốn c_fp, FN tốn c_fn (ngầm giả định ưu đãi luôn thành công)."""
    pred = (proba >= threshold).astype(int)
    _, fp, fn, _ = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return fp * c_fp + fn * c_fn


def cost_curve(y_true, proba, c_fp, c_fn, thresholds=None, save=None):
    """Tổng chi phí theo ngưỡng, so với ngưỡng lý thuyết t* = c_fp / (c_fp + c_fn)
    (Elkan, 2001 — chỉ đúng khi xác suất đã calibrate)."""
    y_true = np.asarray(y_true)
    thresholds = np.linspace(0.01, 0.99, 99) if thresholds is None else thresholds
    costs = np.array([expected_cost(y_true, proba, t, c_fp, c_fn) for t in thresholds])
    t_best, t_theory = thresholds[costs.argmin()], c_fp / (c_fp + c_fn)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thresholds, costs)
    ax.axvline(t_best, color="g", ls="--", label=f"thực nghiệm t = {t_best:.2f}")
    ax.axvline(t_theory, color="r", ls=":", label=f"lý thuyết t* = {t_theory:.3f}")
    ax.axvline(0.5, color="gray", ls="-.", label="mặc định 0.5")
    ax.set(xlabel="Ngưỡng", ylabel="Tổng chi phí", title=f"Chi phí theo ngưỡng (C_FP = {c_fp}, C_FN = {c_fn})")
    ax.legend()
    fig.tight_layout()
    _save(fig, save)
    return {"t_best": t_best, "t_theory": t_theory, "cost_best": costs.min(),
            "cost_at_0.5": expected_cost(y_true, proba, 0.5, c_fp, c_fn)}, fig


def expected_cost_r(y_true, proba, threshold, c_offer, clv, r):
    """Mô hình chi phí có tỷ lệ giữ chân r (ưu đãi chỉ giữ được r khách sắp rời đi).
    TP: c_offer + (1 - r) * clv | FP: c_offer | FN: clv | TN: 0"""
    pred = (proba >= threshold).astype(int)
    _, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return tp * (c_offer + (1 - r) * clv) + fp * c_offer + fn * clv


def cost_curve_r(y_true, proba, c_offer, clv, r, thresholds=None, save=None):
    """Đường chi phí + hai phương án cơ sở (không gửi ai / gửi tất cả).
    Ngưỡng lý thuyết: t* = c_offer / (r * clv)."""
    y_true = np.asarray(y_true)
    thresholds = np.linspace(0.01, 0.99, 99) if thresholds is None else thresholds
    costs = np.array([expected_cost_r(y_true, proba, t, c_offer, clv, r) for t in thresholds])
    n, n_pos = len(y_true), y_true.sum()
    base_none = n_pos * clv
    base_all = n * c_offer + n_pos * (1 - r) * clv
    t_best, t_theory = thresholds[costs.argmin()], c_offer / (r * clv)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thresholds, costs, label="mô hình")
    ax.axhline(base_none, color="purple", ls=":", label="không gửi ai")
    ax.axhline(base_all, color="orange", ls=":", label="gửi tất cả")
    ax.axvline(t_best, color="g", ls="--", label=f"thực nghiệm t = {t_best:.2f}")
    if t_theory < 1:
        ax.axvline(t_theory, color="r", ls=":", label=f"lý thuyết t* = {t_theory:.3f}")
    ax.set(xlabel="Ngưỡng", ylabel="Tổng chi phí",
           title=f"Chi phí theo ngưỡng (C_offer = {c_offer}, CLV = {clv}, r = {r})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, save)
    best = costs.min()
    return {"t_best": t_best, "t_theory": t_theory, "cost_best": best,
            "cost_at_0.5": expected_cost_r(y_true, proba, 0.5, c_offer, clv, r),
            "base_none": base_none, "base_all": base_all,
            "saving_vs_best_baseline_%": 100 * (1 - best / min(base_none, base_all)),
            "flagged_%": 100 * (proba >= t_best).mean()}, fig


def cost_sensitivity(y_true, proba, c_fp=1.0, ratios=(5, 10, 15, 20, 30)):
    """Độ nhạy theo tỷ lệ C_FN / C_FP (mô hình chi phí đơn giản)."""
    rows = []
    for k in ratios:
        res, fig = cost_curve(y_true, proba, c_fp, c_fp * k)
        plt.close(fig)
        rows.append({"C_FN / C_FP": k, "t thực nghiệm": res["t_best"], "t* lý thuyết": res["t_theory"],
                     "Tiết kiệm so với 0.5 (%)": 100 * (1 - res["cost_best"] / res["cost_at_0.5"])})
    return pd.DataFrame(rows).set_index("C_FN / C_FP")


def cost_sensitivity_r(y_true, proba, c_offer, clv, rs=(0.1, 0.2, 0.3, 0.5, 1.0)):
    """Độ nhạy theo tỷ lệ giữ chân r."""
    rows = []
    for r in rs:
        res, fig = cost_curve_r(y_true, proba, c_offer, clv, r)
        plt.close(fig)
        rows.append({"r": r, "t thực nghiệm": res["t_best"], "t* lý thuyết": res["t_theory"],
                     "Khách bị gắn cờ (%)": res["flagged_%"],
                     "Tiết kiệm so với PA cơ sở tốt nhất (%)": res["saving_vs_best_baseline_%"]})
    return pd.DataFrame(rows).set_index("r")


# =====================================================================
# 6. Đa cộng tuyến
# =====================================================================
def vif(df_num):
    """Variance Inflation Factor: VIF_j = 1 / (1 - R²_j), với R²_j khi hồi quy cột j theo các cột còn lại.
    Quy ước thường dùng: VIF > 5 (hoặc > 10) -> đa cộng tuyến đáng kể."""
    X = df_num.astype(float).values
    out = {}
    for j, c in enumerate(df_num.columns):
        others = np.delete(X, j, axis=1)
        r2 = LinearRegression().fit(others, X[:, j]).score(others, X[:, j])
        out[c] = np.inf if r2 >= 1 else 1 / (1 - r2)
    return pd.Series(out, name="VIF").sort_values(ascending=False)


def r2_explained(df, target, predictors):
    """R² khi hồi quy `target` theo các cột `predictors` (one-hot nếu là biến phân loại)."""
    D = pd.get_dummies(df[predictors], drop_first=True).astype(float)
    return LinearRegression().fit(D, df[target]).score(D, df[target])


# =====================================================================
# 7. XAI: SHAP, permutation importance, explain()
# =====================================================================
# Biến tạo thêm trong pipeline được gộp về biến gốc khi tính độ quan trọng
DERIVED_GROUPS = {"tenure_group": "tenure"}


def _split_pipeline(model):
    """Tách Pipeline thành (bước tiền xử lý, bộ phân loại cuối).
    Với imblearn Pipeline, bước SMOTE tự bị bỏ qua khi transform."""
    return model[:-1], model[-1]


def _transform(pre, X):
    Xt = pre.transform(X)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    return np.asarray(Xt, dtype=float)


def _feature_names(pre):
    """Tên cột sau mã hóa. Bước FunctionTransformer không có tên -> lấy từ bước cuối có tên."""
    try:
        return list(pre.get_feature_names_out())
    except Exception:
        for _, step in reversed(pre.steps):
            if hasattr(step, "get_feature_names_out"):
                try:
                    return list(step.get_feature_names_out())
                except Exception:
                    continue
    raise ValueError("Không lấy được tên đặc trưng từ pipeline.")


def _base_columns(pre, X):
    """Tên cột trước khi one-hot: cột của X + cột khai báo trong ColumnTransformer (kể cả biến tạo thêm)."""
    cols = set(X.columns)
    for _, step in pre.steps:
        for _, _, c in getattr(step, "transformers_", []):
            if isinstance(c, (list, tuple)):
                cols.update(map(str, c))
    return cols


def _pretty_names(raw_names, base_cols):
    """'num__tenure' -> 'tenure'; 'Contract_Month-to-month' -> 'Contract: Month-to-month'."""
    out = []
    for n in raw_names:
        raw = n.split("__", 1)[-1]
        match = [c for c in base_cols if raw == c or raw.startswith(c + "_")]
        col = max(match, key=len) if match else raw
        out.append(raw if raw == col else f"{col}: {raw[len(col) + 1:]}")
    return out


def _group(name, groups=DERIVED_GROUPS):
    """'Contract: Month-to-month' -> 'Contract'; 'tenure_group: 0-12' -> 'tenure'."""
    base = name.split(": ", 1)[0]
    return groups.get(base, base)


def shap_unit(model):
    """Đơn vị của giá trị SHAP: log-odds (tuyến tính, boosting) hoặc xác suất (cây/rừng của sklearn)."""
    clf = model[-1]
    if hasattr(clf, "coef_") or hasattr(clf, "get_booster") or \
            type(clf).__name__.startswith(("CatBoost", "LGBM")):
        return "log-odds"
    return "xác suất"


def shap_explanation(model, X, X_background, max_background=100, seed=42):
    """shap.Explanation trên không gian đặc trưng đã biến đổi (đơn vị: xem shap_unit).
    Tên đặc trưng được làm gọn; biến số hiển thị giá trị gốc (chưa chuẩn hóa)."""
    pre, clf = _split_pipeline(model)
    Xt = _transform(pre, X)
    if hasattr(clf, "coef_"):                                    # Logistic Regression, linear SVM
        bg = _transform(pre, X_background.sample(min(max_background, len(X_background)), random_state=seed))
        explainer = shap.LinearExplainer(clf, bg)
    elif hasattr(clf, "get_booster") or hasattr(clf, "estimators_") or \
            type(clf).__name__.startswith(("LGBM", "DecisionTree")):
        explainer = shap.TreeExplainer(clf)
    else:                                                        # SVM-RBF, MLP...: chậm hơn
        bg = _transform(pre, X_background.sample(min(max_background, len(X_background)), random_state=seed))
        explainer = shap.Explainer(lambda a: clf.predict_proba(a)[:, 1], bg)
    sv = explainer(Xt)
    if sv.values.ndim == 3:                                      # (n, f, 2 lớp) -> lớp churn
        sv = sv[:, :, 1]
    names = _pretty_names(_feature_names(pre), _base_columns(pre, X))
    sv.feature_names = names
    disp = sv.data.astype(object).copy()
    for j, n in enumerate(names):
        if n in X.columns:                                       # biến số: hiện giá trị gốc
            disp[:, j] = X[n].to_numpy()
    sv.display_data = disp
    return sv


def shap_global(model, X, X_background, max_display=15, title=None, save=None):
    """Biểu đồ beeswarm + bảng mean|SHAP| đã gộp one-hot và biến tạo thêm về cột gốc."""
    sv = shap_explanation(model, X, X_background)
    plt.figure()
    shap.plots.beeswarm(sv, max_display=max_display, show=False)
    plt.title(f"{title or ''} (SHAP, đơn vị {shap_unit(model)})".strip())
    if save:
        plt.savefig(save, dpi=150, bbox_inches="tight")
    imp = (pd.Series(np.abs(sv.values).mean(0), index=sv.feature_names)
           .groupby(_group).sum().sort_values(ascending=False))
    return imp.rename("mean |SHAP|"), sv


def shap_local(model, x_row, X_background, max_display=10, save=None):
    """Biểu đồ waterfall cho một khách hàng (x_row: DataFrame một dòng)."""
    sv = shap_explanation(model, x_row, X_background)
    plt.figure()
    shap.plots.waterfall(sv[0], max_display=max_display, show=False)
    if save:
        plt.savefig(save, dpi=150, bbox_inches="tight")
    return sv


def shap_direction(sv, feature):
    """Tương quan Spearman giữa giá trị của một đặc trưng và SHAP của nó.
    > 0: giá trị cao -> tăng nguy cơ; < 0: giá trị cao -> giảm nguy cơ."""
    j = list(sv.feature_names).index(feature)
    return pd.Series(sv.data[:, j].astype(float)).corr(pd.Series(sv.values[:, j]), method="spearman")


def perm_importance(model, X, y, scoring="average_precision", n_repeats=10, seed=42):
    """Permutation importance trên cột gốc — dùng để đối chiếu với SHAP."""
    r = permutation_importance(model, X, y, scoring=scoring, n_repeats=n_repeats,
                               random_state=seed, n_jobs=-1)
    return (pd.DataFrame({"mean": r.importances_mean, "std": r.importances_std}, index=X.columns)
            .sort_values("mean", ascending=False))


def oof_proba(model, X, y, n_splits=5, seed=42):
    """Xác suất ngoài fold trên tập train (không dùng test) — để định nghĩa mức rủi ro."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]


RISK_LEVELS = ("Rất cao", "Cao", "Trung bình", "Theo dõi", "Thấp")


def risk_cutoffs(proba_ref, tops=(0.10, 0.20, 0.30)):
    """Ngưỡng các mức rủi ro theo phân vị: top 10% -> Rất cao, 10–20% -> Cao, 20–30% -> Trung bình."""
    return [float(np.quantile(proba_ref, 1 - t)) for t in tops]


def risk_level(p, cutoffs, threshold=None):
    """Mức rủi ro theo phân vị; dưới top 30% nhưng vẫn vượt ngưỡng phân loại -> 'Theo dõi'."""
    for level, c in zip(RISK_LEVELS, cutoffs):
        if p >= c:
            return level
    if threshold is not None and p >= threshold:
        return "Theo dõi"
    return "Thấp"


def explain(model, customer, X_background, threshold=0.5, top_k=5, proba_model=None, cutoffs=None):
    """API cho dashboard (phần 4).
    - Nhãn và mức rủi ro tính trên xác suất của `model` (cùng thang với `threshold` và `cutoffs`).
    - `churn_proba` hiển thị lấy từ `proba_model` (đã calibrate) nếu có.
    - Giải thích: SHAP của `model`, gộp one-hot về cột gốc; dương = đẩy về phía churn."""
    p_raw = float(model.predict_proba(customer)[0, 1])
    p_show = float(proba_model.predict_proba(customer)[0, 1]) if proba_model is not None else p_raw
    sv = shap_explanation(model, customer, X_background)
    contrib = pd.Series(sv.values[0], index=sv.feature_names).groupby(_group).sum()
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:top_k]
    row = customer.iloc[0]

    def value(f):
        if f not in row.index:
            return None
        v = row[f]
        return v.item() if hasattr(v, "item") else v

    return {
        "churn_proba": round(p_show, 4),
        "calibrated": proba_model is not None,
        "prediction": int(p_raw >= threshold),
        "threshold": float(threshold),
        "risk_level": risk_level(p_raw, cutoffs, threshold) if cutoffs is not None else None,
        "shap_unit": shap_unit(model),
        "top_factors": [{"feature": f, "value": value(f), "shap": round(float(s), 4),
                         "direction": "tăng nguy cơ" if s > 0 else "giảm nguy cơ"}
                        for f, s in top.items()],
    }


# =====================================================================
# 8. Tiện ích hiển thị
# =====================================================================
def _save(fig, path):
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")


def set_plot_style():
    """Kiểu biểu đồ thống nhất cho báo cáo."""
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "legend.frameon": False})


def show(df, precision=3, highlight_max=None, highlight_min=None, gradient=None, caption=None):
    """Bảng HTML định dạng gọn (pandas Styler). Cần `jinja2`; nếu thiếu thì trả về DataFrame thường.
    highlight_max / highlight_min / gradient: danh sách tên cột."""
    try:
        sty = df.style.format(precision=precision, thousands=",")
        if highlight_max:
            sty = sty.highlight_max(subset=highlight_max, color="#c6efce")
        if highlight_min:
            sty = sty.highlight_min(subset=highlight_min, color="#c6efce")
        if gradient:
            sty = sty.background_gradient(subset=gradient, cmap="Blues")
        if caption:
            sty = sty.set_caption(caption)
        return sty.set_table_styles([
            {"selector": "caption", "props": "font-weight:bold; font-size:1.05em; text-align:left; padding:4px 0;"},
            {"selector": "th", "props": "text-align:center; padding:4px 10px;"},
            {"selector": "td", "props": "text-align:right; padding:4px 10px;"},
        ])
    except ImportError:
        return df.round(precision)
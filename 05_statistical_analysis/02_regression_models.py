import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# ==========================================
# 1. CẤU HÌNH & ĐỌC DỮ LIỆU
# ==========================================
DATA_PATH = os.path.join("01_data_protocol", "DATA BUZZ", "[BUZZ GRAB] CH\u1ed0T S\u1ed0_.xlsx")
SHEET_NAME = "FULL_CODED_RAW"
OUTPUT_DIR = os.path.join("05_statistical_analysis", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Đang đọc dữ liệu từ: {DATA_PATH} ...")
df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)

# Biến mục tiêu y_app
l04 = df["L04_APP_OFF_BEHAVIOR"].astype(str).str.strip().str.upper()
y = l04.isin(["ACTUAL_PARTICIPATION", "INTENT_OR_CALL"]).astype(float).values

# 11 biến nhị phân khớp Table XVIII
l05 = df["L05_PRIMARY_GRIEVANCE"].astype(str).str.strip().str.upper()

def to_binary(series):
    return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(float)

X_df = pd.DataFrame({
    "Fee/commission": (l05 == "PLATFORM_FEE_COMMISSION").astype(float),
    "Low net income": (l05 == "LOW_NET_INCOME").astype(float),
    "Economic pressure": to_binary(df["L06_ECONOMIC_PRESSURE"]),
    "Algorithmic opacity": to_binary(df["L07_ALGORITHMIC_OPACITY"]),
    "Perceived unfairness": to_binary(df["L08_PERCEIVED_UNFAIRNESS"]),
    "Platform distrust": to_binary(df["L09_PLATFORM_DISTRUST"]),
    "Autonomy restriction": to_binary(df["L10_AUTONOMY_RESTRICTION"]),
    "ESG-S issue": to_binary(df["L15_ESG_S"]),
    "ESG-G issue": to_binary(df["L16_ESG_G"]),
    "Rule verifiability gap": to_binary(df["L18_RULE_VERIFIABILITY_GAP"]),
    "Contestability gap": to_binary(df["L19_CONTESTABILITY_GAP"]),
})

PREDICTORS_11 = list(X_df.columns)
# Bộ 9 biến sau khi tách 2 biến sinh đôi gây đảo dấu (r = 0.795 và r = 0.765)
PREDICTORS_9 = [c for c in PREDICTORS_11 if c not in ["ESG-S issue", "Rule verifiability gap"]]

# Nhóm nguồn (cho Mixed-Effects và biến giả nguồn cho Firth)
sources = df["SOURCE_PLATFORM"].astype(str).values
source_dummies = pd.get_dummies(df["SOURCE_PLATFORM"], drop_first=True, dtype=float)

# ==========================================
# 2. HÀM ƯỚC LƯỢNG CHUẨN: FIRTH & MIXED-EFFECTS
# ==========================================
def fit_firth_logistic(X_mat, y_vec, max_iter=150, tol=1e-6):
    """Firth's Penalized Likelihood Logistic Regression (Modified Newton-Raphson)."""
    n, p = X_mat.shape
    X_design = np.column_stack([np.ones(n), X_mat])
    beta = np.zeros(p + 1)

    for _ in range(max_iter):
        eta = np.clip(X_design @ beta, -25.0, 25.0)
        pi = 1.0 / (1.0 + np.exp(-eta))
        W = np.maximum(pi * (1.0 - pi), 1e-12)

        I = X_design.T @ (X_design * W[:, None])
        I_inv = np.linalg.pinv(I)
        h = W * np.sum((X_design @ I_inv) * X_design, axis=1)

        U_star = X_design.T @ (y_vec - pi + h * (0.5 - pi))
        step = I_inv @ U_star

        max_step = np.max(np.abs(step))
        if max_step > 3.0:
            step *= 3.0 / max_step

        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new

    eta = np.clip(X_design @ beta, -25.0, 25.0)
    pi = 1.0 / (1.0 + np.exp(-eta))
    W = np.maximum(pi * (1.0 - pi), 1e-12)
    I = X_design.T @ (X_design * W[:, None])
    cov = np.linalg.pinv(I)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    return beta[1:], se[1:]  # Bỏ intercept


def fit_mixed_logistic_gh(X_mat, y_vec, groups, n_quad=20):
    """Random-Intercept Logistic Regression via 20-point Gauss-Hermite Quadrature."""
    n, p = X_mat.shape
    X_design = np.column_stack([np.ones(n), X_mat])
    unique_groups = np.unique(groups)
    group_indices = [np.where(groups == g)[0] for g in unique_groups]

    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_quad)
    z_nodes = np.sqrt(2.0) * gh_x
    log_w = np.log(gh_w / np.sqrt(np.pi))

    def nll_and_grad(params):
        beta = params[:-1]
        log_sigma = np.clip(params[-1], -6.0, 2.5)
        sigma = np.exp(log_sigma)

        eta_fixed = X_design @ beta
        total_ll = 0.0
        grad_beta = np.zeros_like(beta)
        grad_log_sigma = 0.0

        for idx in group_indices:
            Xg = X_design[idx]
            yg = y_vec[idx, None]
            eta = eta_fixed[idx, None] + sigma * z_nodes[None, :]

            log_p = yg * eta - np.logaddexp(0.0, eta)
            ll_q = np.sum(log_p, axis=0) + log_w
            m = np.max(ll_q)
            w_post = np.exp(ll_q - m)
            Z_g = np.sum(w_post)
            total_ll += m + np.log(Z_g)
            w_post = w_post / Z_g

            pi = 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))
            resid = yg - pi
            grad_beta += Xg.T @ (resid @ w_post)
            grad_log_sigma += np.sum((np.sum(resid, axis=0) * (sigma * z_nodes)) * w_post)

        return -total_ll, -np.append(grad_beta, grad_log_sigma)

    init_params = np.zeros(p + 2)
    init_params[0] = -4.0
    init_params[-1] = 1.0
    res = minimize(nll_and_grad, init_params, jac=True, method="BFGS")
    params = res.x

    # Tính ma trận Hessian từ gradient giải tích để lấy Standard Error chính xác
    eps = 1e-5
    k = len(params)
    H = np.zeros((k, k))
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = eps
        _, g_plus = nll_and_grad(params + ei)
        _, g_minus = nll_and_grad(params - ei)
        H[:, i] = (g_plus - g_minus) / (2.0 * eps)
    H = 0.5 * (H + H.T)
    cov = np.linalg.pinv(H)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))

    sigma_u = np.exp(params[-1])
    icc = (sigma_u ** 2) / (sigma_u ** 2 + (np.pi ** 2) / 3.0)
    return params[1:-1], se[1:-1], sigma_u, icc, res.success


def format_or_ci(b, se):
    or_val = np.exp(np.clip(b, -15, 15))
    lci = np.exp(np.clip(b - 1.96 * se, -15, 15))
    uci = np.exp(np.clip(b + 1.96 * se, -15, 15))
    return or_val, lci, uci, f"{or_val:.2f} ({lci:.2f}–{uci:.2f})"


# ==========================================
# 3. CHẠY CÁC MÔ HÌNH HỒI QUY THAY THẾ
# ==========================================
print("\n[1/4] Đang chạy Mô hình 1A (Đơn biến thô) & 1B (Đơn biến chỉnh theo nguồn)...")
m1a_res, m1b_res = {}, {}
for col in PREDICTORS_11:
    # 1A: Unadjusted Firth (1 biến)
    b, se = fit_firth_logistic(X_df[[col]].values, y)
    m1a_res[col] = format_or_ci(b[0], se[0])

    # 1B: Source-adjusted Firth (1 biến + 8 biến giả nguồn)
    X_1b = np.column_stack([X_df[[col]].values, source_dummies.values])
    b_s, se_s = fit_firth_logistic(X_1b, y)
    m1b_res[col] = format_or_ci(b_s[0], se_s[0])

print("[2/4] Đang chạy Mô hình 2A (Firth đa biến đủ 11 biến) & 2B (Firth 9 biến đã tách đa cộng tuyến)...")
X_2a = np.column_stack([X_df[PREDICTORS_11].values, source_dummies.values])
b_2a, se_2a = fit_firth_logistic(X_2a, y)
m2a_res = {col: format_or_ci(b_2a[i], se_2a[i]) for i, col in enumerate(PREDICTORS_11)}

X_2b = np.column_stack([X_df[PREDICTORS_9].values, source_dummies.values])
b_2b, se_2b = fit_firth_logistic(X_2b, y)
m2b_res = {col: format_or_ci(b_2b[i], se_2b[i]) for i, col in enumerate(PREDICTORS_9)}

print("[3/4] Đang chạy Mô hình 3A (Mixed-Effects 11 biến) & 3B (Mixed-Effects 9 biến)...")
b_3a, se_3a, sig_3a, icc_3a, ok_3a = fit_mixed_logistic_gh(X_df[PREDICTORS_11].values, y, sources)
m3a_res = {col: format_or_ci(b_3a[i], se_3a[i]) for i, col in enumerate(PREDICTORS_11)}
print(f"      -> Mixed-Effects 11 biến: converged={ok_3a}, sigma_source={sig_3a:.3f}, ICC={icc_3a:.3f}")

b_3b, se_3b, sig_3b, icc_3b, ok_3b = fit_mixed_logistic_gh(X_df[PREDICTORS_9].values, y, sources)
m3b_res = {col: format_or_ci(b_3b[i], se_3b[i]) for i, col in enumerate(PREDICTORS_9)}
print(f"      -> Mixed-Effects 9 biến : converged={ok_3b}, sigma_source={sig_3b:.3f}, ICC={icc_3b:.3f}")

# ==========================================
# 4. TỔNG HỢP BẢNG SO SÁNH & VẼ FOREST PLOT
# ==========================================
print("[4/4] Đang xuất bảng so sánh CSV và biểu đồ Forest Plot...")

# Số liệu gốc từ Table XVIII (Grab_v3.docx) để đối chiếu
table18_old = {
    "Fee/commission": "1.76 (0.34–25.62)",
    "Low net income": "6.62 (0.73–393.16)",
    "Economic pressure": "0.13 (0.002–0.62)",
    "Algorithmic opacity": "0.29 (0.10–0.66)",
    "Perceived unfairness": "1.38 (0.48–5.90)",
    "Platform distrust": "0.60 (0.10–2.14)",
    "Autonomy restriction": "1.09 (0.48–2.20)",
    "ESG-S issue": "0.59 (0.01–18.76)",
    "ESG-G issue": "1.11 (0.44–2.95)",
    "Rule verifiability gap": "1.29 (0.65–3.20)",
    "Contestability gap": "9.49 (2.35–114.74)",
}

rows = []
for col in PREDICTORS_11:
    rows.append({
        "Factor": col,
        "Old_TableXVIII_L2": table18_old[col],
        "M1A_Unadjusted": m1a_res[col][3],
        "M1B_SourceAdj_Single": m1b_res[col][3],
        "M2A_Firth_11vars": m2a_res[col][3],
        "M2B_Firth_9vars_Reduced": m2b_res[col][3] if col in m2b_res else "Dropped (collinear)",
        "M3A_Mixed_11vars": m3a_res[col][3],
        "M3B_Mixed_9vars_Reduced": m3b_res[col][3] if col in m3b_res else "Dropped (collinear)",
    })

comp_df = pd.DataFrame(rows)
csv_out = os.path.join(OUTPUT_DIR, "04_regression_comparison_OR_CI.csv")
comp_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

print("\n=== BẢNG SO SÁNH OR (95% CI) GIỮA CÁC MÔ HÌNH ===")
print(comp_df.to_string(index=False))

# Vẽ Forest Plot so sánh 3 mô hình chủ chốt trên 9 biến đã tách đa cộng tuyến
fig, ax = plt.subplots(figsize=(10, 6.5))
y_pos = np.arange(len(PREDICTORS_9))
offsets = [-0.22, 0.0, 0.22]
models_plot = [
    ("M1B: Source-Adjusted (Single)", m1b_res, "#1f77b4", "o"),
    ("M2B: Firth Penalized (9 vars)", m2b_res, "#d62728", "s"),
    ("M3B: Mixed-Effects (9 vars)", m3b_res, "#2ca02c", "^"),
]

for (label, res_dict, color, marker), off in zip(models_plot, offsets):
    ors = [res_dict[c][0] for c in PREDICTORS_9]
    lcis = [res_dict[c][1] for c in PREDICTORS_9]
    ucis = [res_dict[c][2] for c in PREDICTORS_9]
    err_low = [o - l for o, l in zip(ors, lcis)]
    err_high = [u - o for o, u in zip(ors, ucis)]
    ax.errorbar(
        ors, y_pos + off, xerr=[err_low, err_high],
        fmt=marker, color=color, capsize=3, label=label, markersize=6
    )

ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
ax.set_xscale("log")
ax.set_yticks(y_pos)
ax.set_yticklabels(PREDICTORS_9)
ax.invert_yaxis()
ax.set_xlabel("Adjusted Odds Ratio (log scale, 95% CI)")
ax.set_title("Comparison of Alternative Regression Models (N = 11,308)")
ax.legend(loc="lower right")
plt.tight_layout()
plot_out = os.path.join(OUTPUT_DIR, "04_regression_forest_plot.png")
plt.savefig(plot_out, dpi=300)
plt.close()

print(f"\nHoàn tất! Đã lưu bảng CSV tại: {csv_out}")
print(f"Đã lưu biểu đồ Forest Plot tại: {plot_out}")

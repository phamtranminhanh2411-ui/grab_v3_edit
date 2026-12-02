import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & ĐỌC DỮ LIỆU
# ==========================================
DATA_PATH = os.path.join("01_data_protocol", "DATA BUZZ", "[BUZZ GRAB] CH\u1ed0T S\u1ed0_.xlsx")
SHEET_NAME = "FULL_CODED_RAW"
OUTPUT_DIR = os.path.join("05_statistical_analysis", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Đang đọc dữ liệu từ: {DATA_PATH} (Sheet: {SHEET_NAME})...")
df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)
print(f"Tổng số bản ghi: {len(df)}")

# ==========================================
# 2. TẠO BIẾN MỤC TIÊU y_app VÀ 11 BIẾN NHỊ PHÂN (KHỚP TABLE XVIII)
# ==========================================
l04 = df["L04_APP_OFF_BEHAVIOR"].astype(str).str.strip().str.upper()
df["y_app"] = l04.isin(["ACTUAL_PARTICIPATION", "INTENT_OR_CALL"]).astype(int)
print(f"Tổng số ca app-off dương tính (y_app = 1): {df['y_app'].sum()} ({df['y_app'].mean()*100:.2f}%)")

l05 = df["L05_PRIMARY_GRIEVANCE"].astype(str).str.strip().str.upper()

def to_binary(series):
    return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(int)

X = pd.DataFrame({
    "Fee/commission": (l05 == "PLATFORM_FEE_COMMISSION").astype(int),
    "Low net income": (l05 == "LOW_NET_INCOME").astype(int),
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

# ==========================================
# 3. KIỂM TRA CÁC NGUỒN CÓ 0 CA APP-OFF (ZERO-CELL / SEPARATION CHECK)
# ==========================================
source_summary = (
    df.groupby("SOURCE_PLATFORM")["y_app"]
    .agg(total_records="count", app_off_positive="sum")
    .reset_index()
)
source_summary["app_off_rate_pct"] = (
    source_summary["app_off_positive"] / source_summary["total_records"] * 100
).round(2)
source_summary["zero_cell_flag"] = source_summary["app_off_positive"] == 0
source_summary = source_summary.sort_values(by=["app_off_positive", "total_records"], ascending=[False, False])

source_summary.to_csv(os.path.join(OUTPUT_DIR, "01_source_zero_cell_check.csv"), index=False, encoding="utf-8-sig")
print("\n=== 1. KIỂM TRA NGUỒN 0 CA APP-OFF (SEPARATION CHECK) ===")
print(source_summary.to_string(index=False))

# ==========================================
# 4. MA TRẬN TƯƠNG QUAN (SPEARMAN / PHI) CHO 11 BIẾN TABLE XVIII
# ==========================================
corr_matrix = X.corr(method="spearman").round(3)
corr_matrix.to_csv(os.path.join(OUTPUT_DIR, "02_correlation_matrix_spearman.csv"), encoding="utf-8-sig")

# Lọc các cặp biến có tương quan cao (|r| >= 0.40)
high_corr_pairs = []
cols = list(X.columns)
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        r = corr_matrix.iloc[i, j]
        if abs(r) >= 0.40:
            high_corr_pairs.append({
                "Var_1": cols[i],
                "Var_2": cols[j],
                "Correlation_r": r
            })

high_corr_df = pd.DataFrame(high_corr_pairs).sort_values(by="Correlation_r", ascending=False)
high_corr_df.to_csv(os.path.join(OUTPUT_DIR, "02b_high_correlation_pairs.csv"), index=False, encoding="utf-8-sig")
print("\n=== 2. CÁC CẶP BIẾN TƯƠNG QUAN CAO (|r| >= 0.40) ===")
print(high_corr_df.to_string(index=False) if not high_corr_df.empty else "Không có cặp nào >= 0.40")

# Vẽ và lưu biểu đồ Heatmap
plt.figure(figsize=(11, 9))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1)
plt.title("Correlation Matrix of 11 Binary Predictors (Table XVIII, N = 11,308)")
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_correlation_heatmap.png"), dpi=300)
plt.close()

# ==========================================
# 5. TÍNH CHỈ SỐ VIF (VARIANCE INFLATION FACTOR)
# ==========================================
corr_np = np.corrcoef(X.values, rowvar=False)
try:
    vif_vals = np.diag(np.linalg.inv(corr_np))
except np.linalg.LinAlgError:
    vif_vals = np.diag(np.linalg.pinv(corr_np))

vif_df = pd.DataFrame({
    "Variable": cols,
    "Prevalence_pct": (X.mean().values * 100).round(2),
    "VIF": np.round(vif_vals, 3)
}).sort_values(by="VIF", ascending=False)

vif_df["Severity"] = np.where(
    vif_df["VIF"] >= 10, "Severe (>=10)",
    np.where(vif_df["VIF"] >= 5, "Moderate (5-10)", "Acceptable (<5)")
)
vif_df.to_csv(os.path.join(OUTPUT_DIR, "03_vif_table.csv"), index=False, encoding="utf-8-sig")

print("\n=== 3. BẢNG CHẨN ĐOÁN ĐA CỘNG TUYẾN (VIF) ===")
print(vif_df.to_string(index=False))

# ==========================================
# 6. KIỂM TRA RIÊNG TƯƠNG QUAN VỚI ECONOMIC PRESSURE (GIẢI THÍCH OR = 0.129)
# ==========================================
econ_corr = corr_matrix["Economic pressure"].drop("Economic pressure").sort_values(ascending=False)
print("\n=== 4. TƯƠNG QUAN CỦA ECONOMIC PRESSURE VỚI 10 BIẾN CÒN LẠI ===")
print(econ_corr.to_string())

print(f"\nHoàn tất! Đã lưu toàn bộ bảng CSV và Heatmap vào thư mục: {OUTPUT_DIR}")
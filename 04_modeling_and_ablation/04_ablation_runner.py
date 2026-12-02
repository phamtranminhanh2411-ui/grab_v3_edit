import os
import glob
import json
import time
import importlib.util
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

warnings.filterwarnings("ignore")

# ==========================================
# 1. NẠP TRỰC TIẾP MODULE 03_se_mtl_model.py
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
M03_PATH = os.path.join(SCRIPT_DIR, "03_se_mtl_model.py")
spec = importlib.util.spec_from_file_location("se_mtl_module", M03_PATH)
m03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m03)

OUTPUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 2026
N_SPLITS = 5
N_BOOT = 1000

# ==========================================
# 2. CẤU HÌNH 5 BIẾN THỂ ABLATION STUDY (REQ 10)
# ==========================================
ABLATION_VARIANTS = [
    {
        "id": "V1_DeepMTL_Original",
        "label": "DeepMTL (Original Baseline)",
        "use_grl": False,
        "use_evidence_head": False,
        "use_uncertainty_loss": False,
    },
    {
        "id": "V2_SE_MTL_wo_GRL",
        "label": "SE-MTL (w/o Source-Aware GRL)",
        "use_grl": False,
        "use_evidence_head": True,
        "use_uncertainty_loss": True,
    },
    {
        "id": "V3_SE_MTL_wo_EvidenceHead",
        "label": "SE-MTL (w/o 4-Tier Evidence Head)",
        "use_grl": True,
        "use_evidence_head": False,
        "use_uncertainty_loss": True,
    },
    {
        "id": "V4_SE_MTL_wo_Uncertainty",
        "label": "SE-MTL (w/o Uncertainty Weighting)",
        "use_grl": True,
        "use_evidence_head": True,
        "use_uncertainty_loss": False,
    },
    {
        "id": "V5_SE_MTL_Full",
        "label": "Full SE-MTL (Proposed)",
        "use_grl": True,
        "use_evidence_head": True,
        "use_uncertainty_loss": True,
    },
]


# ==========================================
# 3. CÁC HÀM ĐO LƯỜNG: ECE & CLUSTER-BOOTSTRAP (1,000 LẦN)
# ==========================================
def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_tot = len(y_true)
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n_tot) * abs(np.mean(y_true[mask]) - np.mean(y_prob[mask]))
    return float(ece)


def build_cluster_boot_weights(groups: np.ndarray, n_boot: int = 1000, seed: int = 2026):
    """Tạo sẵn bộ trọng số resample theo nhóm phụ thuộc (dùng chung cho mọi mô hình để paired bootstrap chuẩn xác)."""
    unique_g, inv_g = np.unique(groups, return_inverse=True)
    n_groups = len(unique_g)
    rng = np.random.default_rng(seed)
    boot_weights = []
    for _ in range(n_boot):
        sampled_g = rng.integers(0, n_groups, size=n_groups)
        gw = np.bincount(sampled_g, minlength=n_groups)
        boot_weights.append(gw[inv_g])
    return boot_weights


def cluster_bootstrap_ap_ci(y_true: np.ndarray, y_prob: np.ndarray, boot_weights: list):
    aps = []
    for sw in boot_weights:
        if np.dot(sw, y_true) == 0:
            continue
        aps.append(average_precision_score(y_true, y_prob, sample_weight=sw))
    lo, hi = np.percentile(aps, [2.5, 97.5])
    return float(lo), float(hi), np.array(aps, dtype=np.float64)


def paired_cluster_bootstrap(
    y_true: np.ndarray,
    prob_full: np.ndarray,
    prob_other: np.ndarray,
    boot_weights: list,
):
    diff_ap = []
    diff_brier = []
    for sw in boot_weights:
        if np.dot(sw, y_true) == 0:
            continue
        ap_f = average_precision_score(y_true, prob_full, sample_weight=sw)
        ap_o = average_precision_score(y_true, prob_other, sample_weight=sw)
        br_f = brier_score_loss(y_true, prob_full, sample_weight=sw)
        br_o = brier_score_loss(y_true, prob_other, sample_weight=sw)
        diff_ap.append(ap_f - ap_o)
        diff_brier.append(br_f - br_o)

    diff_ap = np.array(diff_ap, dtype=np.float64)
    diff_brier = np.array(diff_brier, dtype=np.float64)

    obs_diff_ap = average_precision_score(y_true, prob_full) - average_precision_score(y_true, prob_other)
    obs_diff_br = brier_score_loss(y_true, prob_full) - brier_score_loss(y_true, prob_other)

    ap_lo, ap_hi = np.percentile(diff_ap, [2.5, 97.5])
    br_lo, br_hi = np.percentile(diff_brier, [2.5, 97.5])

    # Two-sided bootstrap p-value
    p_val_ap = 2.0 * min(np.mean(diff_ap <= 0.0), np.mean(diff_ap >= 0.0))
    p_val_ap = float(min(max(p_val_ap, 1.0 / len(diff_ap)), 1.0))

    return {
        "Delta_PR_AUC": round(float(obs_diff_ap), 4),
        "Delta_PR_AUC_95CI": f"[{ap_lo:.4f}, {ap_hi:.4f}]",
        "Bootstrap_p_value": round(p_val_ap, 4),
        "Delta_Brier_Full_minus_Base": round(float(obs_diff_br), 5),
        "Delta_Brier_95CI": f"[{br_lo:.5f}, {br_hi:.5f}]",
    }


def load_bundle_safely():
    """Gọi load_and_prepare_dataset() từ file 03; tự động tìm file Excel nếu đường dẫn mặc định lệch."""
    try:
        return m03.load_and_prepare_dataset()
    except FileNotFoundError:
        candidates = glob.glob(os.path.join("01_data_protocol", "**", "*.xlsx"), recursive=True)
        candidates += glob.glob(os.path.join("01_data_protocol", "**", "*.csv"), recursive=True)
        if not candidates:
            raise FileNotFoundError("Không tìm thấy file dữ liệu (.xlsx/.csv) trong 01_data_protocol/.")
        print(f"Tự động nhận diện file dữ liệu: {candidates[0]}")
        return m03.load_and_prepare_dataset(data_path=candidates[0])


# ==========================================
# 4. CHẠY ĐỒNG BỘ 5 BIẾN THỂ ABLATION & LƯU OOF
# ==========================================
def main():
    t_start = time.time()
    bundle = load_bundle_safely()
    n = len(bundle["y_app"])
    n_variants = len(ABLATION_VARIANTS)

    oof_matrix = np.zeros((n, n_variants), dtype=np.float32)
    oof_bin_matrix = np.zeros((n, n_variants), dtype=np.int64)
    oof_col_matrix = np.zeros((n, n_variants), dtype=np.float32)
    oof_eco_matrix = np.zeros((n, n_variants), dtype=np.float32)

    variant_ids = [v["id"] for v in ABLATION_VARIANTS]
    variant_labels = [v["label"] for v in ABLATION_VARIANTS]

    print(f"\nĐang tạo sẵn {N_BOOT} bộ trọng số cluster-bootstrap trên {len(np.unique(bundle['groups']))} nhóm phụ thuộc...")
    boot_weights = build_cluster_boot_weights(bundle["groups"], n_boot=N_BOOT, seed=SEED)

    summary_rows = []
    within_source_rows = []

    for idx, cfg in enumerate(ABLATION_VARIANTS):
        t0 = time.time()
        print("\n" + "=" * 72)
        print(f"[{idx+1}/{n_variants}] Đang chạy biến thể: {cfg['label']} ({cfg['id']})")
        print(f"      GRL={cfg['use_grl']} | EvidenceHead={cfg['use_evidence_head']} | UncertaintyLoss={cfg['use_uncertainty_loss']}")
        print("=" * 72)

        res = m03.run_se_mtl_cv(
            bundle,
            n_splits=N_SPLITS,
            use_grl=cfg["use_grl"],
            use_evidence_head=cfg["use_evidence_head"],
            use_uncertainty_loss=cfg["use_uncertainty_loss"],
            seed=SEED,
            verbose=True,
        )

        oof_app = res["oof_app"]
        oof_bin = res["oof_pred_bin"]
        oof_matrix[:, idx] = oof_app
        oof_bin_matrix[:, idx] = oof_bin
        oof_col_matrix[:, idx] = res["oof_col"]
        oof_eco_matrix[:, idx] = res["oof_eco"]

        # Lưu thêm file riêng từng biến thể để phòng hờ
        np.save(os.path.join(OUTPUT_DIR, f"oof_{cfg['id']}.npy"), oof_app)

        # Tính ECE và 95% Cluster-Bootstrap CI cho PR-AUC
        ece = compute_ece(bundle["y_app"], oof_app, n_bins=10)
        ap_lo, ap_hi, _ = cluster_bootstrap_ap_ci(bundle["y_app"], oof_app, boot_weights)

        m = res["metrics"]
        row = {
            "Variant_ID": cfg["id"],
            "Variant_Label": cfg["label"],
            "GRL": "ON" if cfg["use_grl"] else "OFF",
            "Evidence_Head": "ON" if cfg["use_evidence_head"] else "OFF",
            "Uncertainty_Loss": "ON" if cfg["use_uncertainty_loss"] else "OFF",
            "App_ROC_AUC": m["App_ROC_AUC"],
            "App_PR_AUC": m["App_PR_AUC"],
            "App_PR_AUC_95CI": f"{ap_lo:.4f}–{ap_hi:.4f}",
            "App_F1": m["App_F1"],
            "App_Precision": m["App_Precision"],
            "App_Recall": m["App_Recall"],
            "App_Brier": m["App_Brier"],
            "App_ECE": round(ece, 5),
            "TP": m["TP"],
            "FP": m["FP"],
            "FN": m["FN"],
            "TN": m["TN"],
            "Col_PR_AUC": m["Col_PR_AUC"],
            "Eco_PR_AUC": m["Eco_PR_AUC"],
            "Mean_Threshold": m["Mean_Threshold"],
            "Runtime_sec": round(time.time() - t0, 1),
        }
        summary_rows.append(row)

        # Đánh giá phân rã theo từng nguồn có tín hiệu (Within-source breakdown cho Req 4 & 6)
        for src in ["YouTube_Videos", "Facebook_Posts", "Facebook_Comments", "AppStore"]:
            mask = bundle["sources_str"] == src
            if mask.sum() == 0:
                continue
            y_s = bundle["y_app"][mask]
            p_s = oof_app[mask]
            n_pos = int(y_s.sum())
            n_neg = int((y_s == 0).sum())
            auc_s = round(float(roc_auc_score(y_s, p_s)), 4) if (n_pos > 0 and n_neg > 0) else np.nan
            ap_s = round(float(average_precision_score(y_s, p_s)), 4) if n_pos > 0 else np.nan
            within_source_rows.append({
                "Variant_ID": cfg["id"],
                "Source": src,
                "N_total": int(mask.sum()),
                "N_pos": n_pos,
                "Base_Rate_pct": round(float(y_s.mean() * 100), 2),
                "Within_ROC_AUC": auc_s,
                "Within_PR_AUC": ap_s,
            })

        print(f"  -> Hoàn tất {cfg['id']} sau {row['Runtime_sec']}s | PR-AUC={m['App_PR_AUC']} ({row['App_PR_AUC_95CI']}) | F1={m['App_F1']} | Brier={m['App_Brier']} | CM=[TP={m['TP']}, FP={m['FP']}, FN={m['FN']}, TN={m['TN']}]")

    # ==========================================
    # 5. LƯU FILE OOF TỔNG HỢP (oof_preds.npy) & METADATA
    # ==========================================
    oof_preds_path = os.path.join(OUTPUT_DIR, "oof_preds.npy")
    np.save(oof_preds_path, oof_matrix)
    np.save(os.path.join(OUTPUT_DIR, "oof_pred_bins.npy"), oof_bin_matrix)
    np.save(os.path.join(OUTPUT_DIR, "oof_y_true.npy"), bundle["y_app"])
    np.save(os.path.join(OUTPUT_DIR, "oof_groups.npy"), bundle["groups"])
    np.save(os.path.join(OUTPUT_DIR, "oof_sources.npy"), bundle["sources_str"])

    meta = {
        "seed": SEED,
        "n_splits": N_SPLITS,
        "n_boot": N_BOOT,
        "n_samples": n,
        "variant_ids": variant_ids,
        "variant_labels": variant_labels,
    }
    with open(os.path.join(OUTPUT_DIR, "oof_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # ==========================================
    # 6. CHẠY PAIRED CLUSTER-BOOTSTRAP (FULL SE-MTL vs. 4 BIẾN THỂ CÒN LẠI)
    # ==========================================
    print("\nĐang chạy kiểm định Paired Cluster-Bootstrap (1,000 lần): Full SE-MTL vs. từng biến thể...")
    full_idx = variant_ids.index("V5_SE_MTL_Full")
    prob_full = oof_matrix[:, full_idx]

    paired_rows = []
    for idx, cfg in enumerate(ABLATION_VARIANTS):
        if idx == full_idx:
            continue
        p_res = paired_cluster_bootstrap(bundle["y_app"], prob_full, oof_matrix[:, idx], boot_weights)
        paired_rows.append({
            "Comparison": f"Full SE-MTL vs. {cfg['label']}",
            "Comparator_ID": cfg["id"],
            **p_res,
        })

    # Xuất 3 bảng CSV tự động
    summary_df = pd.DataFrame(summary_rows)
    paired_df = pd.DataFrame(paired_rows)
    within_df = pd.DataFrame(within_source_rows)

    summary_csv = os.path.join(OUTPUT_DIR, "05_ablation_summary.csv")
    paired_csv = os.path.join(OUTPUT_DIR, "05_ablation_paired_bootstrap.csv")
    within_csv = os.path.join(OUTPUT_DIR, "05_ablation_within_source.csv")

    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    paired_df.to_csv(paired_csv, index=False, encoding="utf-8-sig")
    within_df.to_csv(within_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print("BẢNG 1: TỔNG HỢP ABLATION STUDY (5 BIẾN THỂ — POOLED OOF)")
    print("=" * 72)
    show_cols = ["Variant_ID", "App_ROC_AUC", "App_PR_AUC", "App_PR_AUC_95CI", "App_F1", "App_Brier", "TP", "FP", "FN", "TN"]
    print(summary_df[show_cols].to_string(index=False))

    print("\n" + "=" * 72)
    print("BẢNG 2: KIỂM ĐỊNH PAIRED CLUSTER-BOOTSTRAP (1,000 LẦN)")
    print("=" * 72)
    print(paired_df.to_string(index=False))

    print("\n" + "=" * 72)
    print("BẢNG 3: HIỆU NĂNG NỘI NGUỒN (WITHIN-SOURCE: YOUTUBE_VIDEOS)")
    print("=" * 72)
    yt_df = within_df[within_df["Source"] == "YouTube_Videos"]
    print(yt_df.to_string(index=False))

    print(f"\nHoàn tất toàn bộ Ablation Study sau {round(time.time() - t_start, 1)} giây!")
    print(f"Đã lưu mảng OOF tại : {oof_preds_path} (shape={oof_matrix.shape})")
    print(f"Đã lưu 3 bảng CSV tại: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
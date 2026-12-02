import os
import glob
import time
import importlib.util
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# ==========================================
# 1. NẠP MODULE 03_se_mtl_model.py & 04_ablation_runner.py
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

m03 = load_module("se_mtl_module", os.path.join(SCRIPT_DIR, "03_se_mtl_model.py"))
m04 = load_module("ablation_module", os.path.join(SCRIPT_DIR, "04_ablation_runner.py"))

SEED = 2026
N_SPLITS = 5
N_BOOT = 1000

# Siêu tham số GRL đã tinh chỉnh (nhẹ hơn để không xóa mất tín hiệu bất mãn)
TUNED_LAMBDA_ADV = 0.04
TUNED_ALPHA_MAX = 0.20


# ==========================================
# 2. CHẠY CÁC BASELINE SKLEARN TRÊN CÙNG 5-FOLD STRATIFIED GROUP CV
# ==========================================
def run_sklearn_cv(bundle: dict, model_name: str, clf_builder):
    n = len(bundle["y_app"])
    oof_prob = np.zeros(n, dtype=np.float32)
    oof_bin = np.zeros(n, dtype=np.int64)
    thresholds = []

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold_idx, (tr_full_idx, te_idx) in enumerate(sgkf.split(bundle["texts"], bundle["y_app"], bundle["groups"])):
        inner_sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED + fold_idx)
        in_tr, in_val = next(inner_sgkf.split(
            bundle["texts"][tr_full_idx], bundle["y_app"][tr_full_idx], bundle["groups"][tr_full_idx]
        ))
        tr_idx = tr_full_idx[in_tr]
        val_idx = tr_full_idx[in_val]

        proc = m03.FoldFeatureProcessor(svd_dim=64, random_state=SEED + fold_idx)
        X_tr = proc.fit_transform(bundle["texts"][tr_idx], bundle["X_num_raw"][tr_idx], bundle["X_cat_raw"][tr_idx])
        X_val = proc.transform(bundle["texts"][val_idx], bundle["X_num_raw"][val_idx], bundle["X_cat_raw"][val_idx])
        X_te = proc.transform(bundle["texts"][te_idx], bundle["X_num_raw"][te_idx], bundle["X_cat_raw"][te_idx])

        clf = clf_builder(SEED + fold_idx)
        clf.fit(X_tr, bundle["y_app"][tr_idx])

        p_val = clf.predict_proba(X_val)[:, 1]
        best_th = m03.find_best_f1_threshold(bundle["y_app"][val_idx], p_val)
        p_te = clf.predict_proba(X_te)[:, 1]

        oof_prob[te_idx] = p_te
        oof_bin[te_idx] = (p_te >= best_th).astype(np.int64)
        thresholds.append(best_th)

    return oof_prob, oof_bin, float(np.mean(thresholds))


def evaluate_oof(y_true, y_prob, y_bin, boot_weights, model_label):
    auc = roc_auc_score(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    ap_lo, ap_hi, _ = m04.cluster_bootstrap_ap_ci(y_true, y_prob, boot_weights)
    brier = brier_score_loss(y_true, y_prob)
    ece = m04.compute_ece(y_true, y_prob, n_bins=10)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_bin, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_bin).ravel()

    return {
        "Model": model_label,
        "ROC_AUC": round(float(auc), 3),
        "PR_AUC": round(float(ap), 3),
        "PR_AUC_95CI": f"{ap_lo:.3f}–{ap_hi:.3f}",
        "F1": round(float(f1), 3),
        "Precision": round(float(prec), 3),
        "Recall": round(float(rec), 3),
        "Brier": round(float(brier), 4),
        "ECE": round(float(ece), 4),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


# ==========================================
# 3. KIỂM ĐỊNH CHUYỂN NGUỒN (LEAVE-ONE-SOURCE-OUT: YOUTUBE_VIDEOS)
# ==========================================
def run_loso_youtube(bundle: dict):
    test_mask = bundle["sources_str"] == "YouTube_Videos"
    test_groups = set(bundle["groups"][test_mask])
    # Loại bỏ mọi bản ghi train chung nhóm phụ thuộc với YouTube_Videos (Purged LOSO)
    train_mask = (~test_mask) & (~np.isin(bundle["groups"], list(test_groups)))

    tr_full_idx = np.where(train_mask)[0]
    te_idx = np.where(test_mask)[0]
    y_te = bundle["y_app"][te_idx]

    inner_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    in_tr, in_val = next(inner_sgkf.split(
        bundle["texts"][tr_full_idx], bundle["y_app"][tr_full_idx], bundle["groups"][tr_full_idx]
    ))
    tr_idx = tr_full_idx[in_tr]
    val_idx = tr_full_idx[in_val]

    proc = m03.FoldFeatureProcessor(svd_dim=64, random_state=SEED)
    X_tr = proc.fit_transform(bundle["texts"][tr_idx], bundle["X_num_raw"][tr_idx], bundle["X_cat_raw"][tr_idx])
    X_val = proc.transform(bundle["texts"][val_idx], bundle["X_num_raw"][val_idx], bundle["X_cat_raw"][val_idx])
    X_te = proc.transform(bundle["texts"][te_idx], bundle["X_num_raw"][te_idx], bundle["X_cat_raw"][te_idx])

    results = []
    # 1) Logistic & ExtraTrees
    for name, clf in [
        ("Logistic Regression", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
        ("ExtraTrees", ExtraTreesClassifier(n_estimators=120, class_weight="balanced", random_state=SEED, n_jobs=-1)),
    ]:
        clf.fit(X_tr, bundle["y_app"][tr_idx])
        p_te = clf.predict_proba(X_te)[:, 1]
        results.append({
            "Model": name,
            "Purged_Train_N": len(tr_full_idx),
            "Test_YouTube_N": len(te_idx),
            "LOSO_ROC_AUC": round(float(roc_auc_score(y_te, p_te)), 3),
            "LOSO_PR_AUC": round(float(average_precision_score(y_te, p_te)), 3),
            "LOSO_Brier": round(float(brier_score_loss(y_te, p_te)), 4),
        })

    # 2) DeepMTL gốc vs. Full SE-MTL (Tuned GRL)
    for name, use_grl, use_ev, use_unc, lam, alp in [
        ("DeepMTL (Original)", False, False, False, 0.0, 0.0),
        ("Full SE-MTL (Tuned GRL)", True, True, True, TUNED_LAMBDA_ADV, TUNED_ALPHA_MAX),
    ]:
        p_te, _, _, _, _, _ = m03.train_one_fold(
            X_tr, bundle["y_app"][tr_idx], bundle["y_ev4"][tr_idx], bundle["y_col"][tr_idx],
            bundle["y_eco"][tr_idx], bundle["source_ids"][tr_idx], bundle["sample_weights"][tr_idx],
            X_val, bundle["y_app"][val_idx], bundle["y_ev4"][val_idx],
            X_te, n_sources=len(bundle["source_names"]),
            use_grl=use_grl, use_evidence_head=use_ev, use_uncertainty_loss=use_unc,
            lambda_adv=lam, alpha_max=alp, seed=SEED
        )
        results.append({
            "Model": name,
            "Purged_Train_N": len(tr_full_idx),
            "Test_YouTube_N": len(te_idx),
            "LOSO_ROC_AUC": round(float(roc_auc_score(y_te, p_te)), 3),
            "LOSO_PR_AUC": round(float(average_precision_score(y_te, p_te)), 3),
            "LOSO_Brier": round(float(brier_score_loss(y_te, p_te)), 4),
        })

    return pd.DataFrame(results)


# ==========================================
# 4. VẼ 3 BIỂU ĐỒ TỰ ĐỘNG (300 DPI)
# ==========================================
def plot_pr_curves(y_true, oof_dict, out_path):
    plt.figure(figsize=(8.2, 6.0))
    base_rate = y_true.mean()
    colors = ["#7f7f7f", "#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]

    for (label, prob), col in zip(oof_dict.items(), colors):
        prec, rec, _ = precision_recall_curve(y_true, prob)
        ap = average_precision_score(y_true, prob)
        lw = 2.4 if "SE-MTL" in label else 1.6
        plt.plot(rec, prec, label=f"{label} (AP = {ap:.3f})", color=col, linewidth=lw)

    plt.axhline(base_rate, color="black", linestyle="--", linewidth=1.0, label=f"No-skill baseline ({base_rate:.3f})")
    plt.xlabel("Recall", fontsize=11)
    plt.ylabel("Precision", fontsize=11)
    plt.title("Precision–Recall Curves (5-Fold StratifiedGroupKFold, Source-Blind)", fontsize=12, fontweight="bold")
    plt.legend(loc="upper right", fontsize=9.5)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_confusion_matrices(y_true, bin_dict, out_path):
    names = list(bin_dict.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.8))
    if len(names) == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        cm = confusion_matrix(y_true, bin_dict[name])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"],
                    annot_kws={"size": 11, "weight": "bold"})
        ax.set_title(name, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Observed")

    plt.suptitle("Out-of-Fold Confusion Matrices (Thresholds Tuned on Internal Validation)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_ablation_bars(ablation_csv_path, tuned_ap, tuned_brier, out_path):
    if not os.path.exists(ablation_csv_path):
        return
    df_ab = pd.read_csv(ablation_csv_path)
    # Cập nhật dòng Full SE-MTL bằng bản đã tinh chỉnh GRL
    mask = df_ab["Variant_ID"] == "V5_SE_MTL_Full"
    df_ab.loc[mask, "Variant_Label"] = f"Full SE-MTL (Tuned GRL λ={TUNED_LAMBDA_ADV})"
    df_ab.loc[mask, "App_PR_AUC"] = round(float(tuned_ap), 4)
    df_ab.loc[mask, "App_Brier"] = round(float(tuned_brier), 5)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    y_pos = np.arange(len(df_ab))
    colors = ["#95a5a6", "#5dade2", "#5dade2", "#5dade2", "#c0392b"]

    ax1.barh(y_pos, df_ab["App_PR_AUC"], color=colors)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_ab["Variant_Label"], fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.55, 0.78)
    ax1.set_xlabel("App-off PR-AUC (Higher is better)")
    ax1.set_title("A. Discrimination (PR-AUC)", fontweight="bold")
    for i, v in enumerate(df_ab["App_PR_AUC"]):
        ax1.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9.5, fontweight="bold")

    ax2.barh(y_pos, df_ab["App_Brier"], color=colors)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(df_ab))
    ax2.invert_yaxis()
    ax2.set_xlabel("App-off Brier Score (Lower is better)")
    ax2.set_title("B. Calibration (Brier Score)", fontweight="bold")
    for i, v in enumerate(df_ab["App_Brier"]):
        ax2.text(v + 0.0002, i, f"{v:.4f}", va="center", fontsize=9.5, fontweight="bold")

    plt.suptitle("SE-MTL Ablation Study: Contribution of Each Module", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# ==========================================
# 5. CHẠY TOÀN BỘ PIPELINE TASK 4
# ==========================================
def main():
    t0 = time.time()
    bundle = m04.load_bundle_safely()
    y_true = bundle["y_app"]
    boot_weights = m04.build_cluster_boot_weights(bundle["groups"], n_boot=N_BOOT, seed=SEED)

    oof_dict = {}
    bin_dict = {}
    rows = []

    print("\n[1/4] Đang chạy 3 mô hình đối chứng sklearn (Source-Blind 5-Fold StratifiedGroupKFold)...")
    baselines = [
        ("Logistic Regression", lambda s: LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=s)),
        ("Random Forest", lambda s: RandomForestClassifier(n_estimators=120, class_weight="balanced", random_state=s, n_jobs=-1)),
        ("ExtraTrees", lambda s: ExtraTreesClassifier(n_estimators=120, class_weight="balanced", random_state=s, n_jobs=-1)),
    ]
    for name, builder in baselines:
        prob, pred_bin, _ = run_sklearn_cv(bundle, name, builder)
        oof_dict[name] = prob
        bin_dict[name] = pred_bin
        rows.append(evaluate_oof(y_true, prob, pred_bin, boot_weights, name))
        print(f"  -> {name}: PR-AUC={rows[-1]['PR_AUC']}, F1={rows[-1]['F1']}, Brier={rows[-1]['Brier']}")

    print("\n[2/4] Nạp OOF của DeepMTL gốc & Chạy Full SE-MTL (Tuned GRL: lambda=0.04, alpha_max=0.20)...")
    # Nạp DeepMTL gốc từ Task 3 nếu đã có, đỡ phải train lại
    v1_path = os.path.join(OUTPUT_DIR, "oof_V1_DeepMTL_Original.npy")
    v1_bins_path = os.path.join(OUTPUT_DIR, "oof_pred_bins.npy")
    if os.path.exists(v1_path) and os.path.exists(v1_bins_path):
        p_deep = np.load(v1_path)
        b_deep = np.load(v1_bins_path)[:, 0]
    else:
        res_v1 = m03.run_se_mtl_cv(bundle, use_grl=False, use_evidence_head=False, use_uncertainty_loss=False, seed=SEED, verbose=False)
        p_deep, b_deep = res_v1["oof_app"], res_v1["oof_pred_bin"]

    oof_dict["DeepMTL (Original)"] = p_deep
    bin_dict["DeepMTL (Original)"] = b_deep
    rows.append(evaluate_oof(y_true, p_deep, b_deep, boot_weights, "DeepMTL (Original)"))

    res_tuned = m03.run_se_mtl_cv(
        bundle,
        n_splits=N_SPLITS,
        use_grl=True,
        use_evidence_head=True,
        use_uncertainty_loss=True,
        lambda_adv=TUNED_LAMBDA_ADV,
        alpha_max=TUNED_ALPHA_MAX,
        seed=SEED,
        verbose=True,
    )
    np.save(os.path.join(OUTPUT_DIR, "oof_V5_SE_MTL_Tuned.npy"), res_tuned["oof_app"])
    oof_dict["Full SE-MTL (Tuned)"] = res_tuned["oof_app"]
    bin_dict["Full SE-MTL (Tuned)"] = res_tuned["oof_pred_bin"]
    rows.append(evaluate_oof(y_true, res_tuned["oof_app"], res_tuned["oof_pred_bin"], boot_weights, "Full SE-MTL (Tuned)"))

    bench_df = pd.DataFrame(rows)
    bench_csv = os.path.join(OUTPUT_DIR, "06_benchmark_comparison.csv")
    bench_df.to_csv(bench_csv, index=False, encoding="utf-8-sig")

    print("\n[3/4] Đang chạy kiểm định chuyển nguồn (Purged Leave-One-Source-Out: YouTube_Videos)...")
    loso_df = run_loso_youtube(bundle)
    loso_csv = os.path.join(OUTPUT_DIR, "06_loso_youtube_transfer.csv")
    loso_df.to_csv(loso_csv, index=False, encoding="utf-8-sig")

    print("\n[4/4] Đang tự động vẽ 3 biểu đồ (300 DPI) & xuất bảng Markdown đồng bộ số liệu...")
    plot_pr_curves(y_true, oof_dict, os.path.join(OUTPUT_DIR, "06_fig_pr_curves.png"))
    plot_confusion_matrices(
        y_true,
        {k: bin_dict[k] for k in ["ExtraTrees", "DeepMTL (Original)", "Full SE-MTL (Tuned)"]},
        os.path.join(OUTPUT_DIR, "06_fig_confusion_matrices.png"),
    )
    plot_ablation_bars(
        os.path.join(OUTPUT_DIR, "05_ablation_summary.csv"),
        average_precision_score(y_true, res_tuned["oof_app"]),
        brier_score_loss(y_true, res_tuned["oof_app"]),
        os.path.join(OUTPUT_DIR, "06_fig_ablation_bars.png"),
    )

    # Xuất file Markdown tự động để copy thẳng vào Word (tránh 100% lệch số 0.712/0.713)
    md_path = os.path.join(OUTPUT_DIR, "06_auto_tables_for_manuscript.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Auto-Generated Benchmark & Transfer Tables (Req 10 — Single Source of Truth)\n\n")
        f.write("## Table A. 5-Fold StratifiedGroupKFold Comparison (Source-Blind)\n\n")
        f.write(bench_df.to_markdown(index=False) if hasattr(bench_df, "to_markdown") else bench_df.to_string(index=False))
        f.write("\n\n## Table B. Purged Leave-One-Source-Out Transfer (Held-Out: YouTube_Videos)\n\n")
        f.write(loso_df.to_markdown(index=False) if hasattr(loso_df, "to_markdown") else loso_df.to_string(index=False))

    print("\n" + "=" * 72)
    print("BẢNG A: SO SÁNH ĐỐI CHỨNG 5-FOLD STRATIFIED GROUP CV (SOURCE-BLIND)")
    print("=" * 72)
    print(bench_df.to_string(index=False))

    print("\n" + "=" * 72)
    print("BẢNG B: KIỂM ĐỊNH CHUYỂN NGUỒN (PURGED LOSO — YOUTUBE_VIDEOS)")
    print("=" * 72)
    print(loso_df.to_string(index=False))

    print(f"\nHoàn tất Task 4 sau {round(time.time() - t0, 1)} giây!")
    print(f"Đã xuất 3 biểu đồ PNG (300 DPI) + 2 bảng CSV + file Markdown tại: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

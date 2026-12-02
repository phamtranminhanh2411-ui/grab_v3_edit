import os
import re
import random
import warnings
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# ==========================================
# 1. CỐ ĐỊNH SEED TÁI LẬP
# ==========================================
def seed_everything(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. TIỀN XỬ LÝ CỘT & TẠO NHÓM PHỤ THUỘC / NHÃN 4 TẦNG
# ==========================================
NUMERIC_11_COLS = [
    "L06_ECONOMIC_PRESSURE",
    "L07_ALGORITHMIC_OPACITY",
    "L08_PERCEIVED_UNFAIRNESS",
    "L09_PLATFORM_DISTRUST",
    "L10_AUTONOMY_RESTRICTION",
    "L14_ESG_E",
    "L15_ESG_S",
    "L16_ESG_G",
    "L17_TRANSACTION_AUDIT_GAP",
    "L18_RULE_VERIFIABILITY_GAP",
    "L19_CONTESTABILITY_GAP",
]
CAT_COLS = ["L02_STAKEHOLDER", "L05_PRIMARY_GRIEVANCE"]


def _parse_binary(series: pd.Series) -> np.ndarray:
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().sum() > len(series) * 0.5:
        return (num.fillna(0) > 0).astype(np.int64).values
    s = series.fillna("").astype(str).str.strip().str.upper()
    neg_vals = {"", "0", "0.0", "NONE", "NO", "FALSE", "NAN", "NULL", "NO_EVIDENCE", "NOT_APPLICABLE"}
    return (~s.isin(neg_vals)).astype(np.int64).values


def _parse_reliability_weights(df: pd.DataFrame, delta: float = 0.35, w_min: float = 0.25) -> np.ndarray:
    n = len(df)
    # 1) Confidence c_i từ L22_CODER_CONFIDENCE
    if "L22_CODER_CONFIDENCE" in df.columns:
        raw_c = df["L22_CODER_CONFIDENCE"]
        num_c = pd.to_numeric(raw_c, errors="coerce")
        if num_c.notna().sum() > n * 0.5:
            c_vals = num_c.fillna(num_c.median()).values.astype(np.float32)
            max_v = np.nanmax(c_vals) if len(c_vals) > 0 else 1.0
            if max_v > 1.0:
                c_vals = c_vals / max_v
        else:
            s = raw_c.fillna("").astype(str).str.strip().str.upper()
            c_map = {"HIGH": 1.0, "MEDIUM": 0.75, "MODERATE": 0.75, "LOW": 0.50}
            c_vals = s.map(c_map).fillna(0.80).values.astype(np.float32)
    else:
        c_vals = np.ones(n, dtype=np.float32)

    # 2) Ambiguity a_i từ L23_AMBIGUOUS
    if "L23_AMBIGUOUS" in df.columns:
        a_vals = _parse_binary(df["L23_AMBIGUOUS"]).astype(np.float32)
    else:
        a_vals = np.zeros(n, dtype=np.float32)

    w = np.clip(c_vals * (1.0 - delta * a_vals), w_min, 1.0).astype(np.float32)

    # Nếu có cột đánh dấu bản ghi đã thẩm định thủ công -> gán w_i = 1.0
    if "HUMAN_ADJUDICATED" in df.columns:
        human_mask = _parse_binary(df["HUMAN_ADJUDICATED"]) == 1
        w[human_mask] = 1.0

    return w


def _build_dependence_groups(df: pd.DataFrame) -> np.ndarray:
    """Liên kết bản ghi trùng văn bản chuẩn hóa hoặc trùng URL thành các nhóm phụ thuộc (Union-Find)."""
    if "EVENT_GROUP_ID" in df.columns:
        return df["EVENT_GROUP_ID"].astype(str).values

    n = len(df)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    # Nhóm theo văn bản chuẩn hóa
    texts = df["TEXT_FOR_CODING"].fillna("").astype(str).str.lower().apply(
        lambda x: re.sub(r"\s+", " ", x).strip()
    )
    seen_text = {}
    for idx, t in enumerate(texts):
        if len(t) >= 15:
            if t in seen_text:
                union(idx, seen_text[t])
            else:
                seen_text[t] = idx

    # Nhóm theo URL gốc (loại bỏ query dư)
    if "SOURCE_URL" in df.columns:
        urls = df["SOURCE_URL"].fillna("").astype(str).str.strip().str.lower()
        seen_url = {}
        for idx, u in enumerate(urls):
            if u and u not in {"nan", "none", ""}:
                if u in seen_url:
                    union(idx, seen_url[u])
                else:
                    seen_url[u] = idx

    roots = np.array([find(i) for i in range(n)])
    _, group_ids = np.unique(roots, return_inverse=True)
    return group_ids


def load_and_prepare_dataset(
    data_path: str = os.path.join("01_data_protocol", "DATA BUZZ", "[BUZZ GRAB] CH\u1ed0T S\u1ed0_.xlsx"),
    sheet_name: str = "FULL_CODED_RAW",
):
    print(f"Đang đọc dữ liệu từ: {data_path} (Sheet: {sheet_name})...")
    if data_path.endswith(".xlsx"):
        df = pd.read_excel(data_path, sheet_name=sheet_name)
    else:
        df = pd.read_csv(data_path)

    # Nhãn nhị phân y_app (chuẩn Grab_v3)
    l04 = df["L04_APP_OFF_BEHAVIOR"].fillna("").astype(str).str.strip().str.upper()
    y_app = l04.isin(["ACTUAL_PARTICIPATION", "INTENT_OR_CALL"]).astype(np.int64).values

    # Nhãn 4 tầng bằng chứng (ưu tiên dùng cột chính thức EVIDENCE_TIER_4 nếu đã có từ dữ liệu sạch)
    if "EVIDENCE_TIER_4" in df.columns:
        y_ev4 = pd.to_numeric(df["EVIDENCE_TIER_4"], errors="coerce").fillna(0).astype(np.int64).values
        ev_mode = "OFFICIAL_4_TIER"
    else:
        # Bản giả lập bảo toàn 100% tương thích với y_app:
        # 0 = No signal, 1 = Indirect/Reporting stance (y_app=0), 2 = Intent/Call (y_app=1), 3 = Actual Participation (y_app=1)
        l03 = df["L03_APP_OFF_STANCE"].fillna("").astype(str).str.strip().str.upper()
        non_neutral_stance = ~l03.isin({"", "0", "NONE", "NO_STANCE", "NEUTRAL", "NAN", "NULL", "NOT_APPLICABLE", "NO_EVIDENCE"})
        y_ev4 = np.zeros(len(df), dtype=np.int64)
        y_ev4[(y_app == 0) & non_neutral_stance] = 1
        y_ev4[l04 == "INTENT_OR_CALL"] = 2
        y_ev4[l04 == "ACTUAL_PARTICIPATION"] = 3
        ev_mode = "PROVISIONAL_4_TIER"

    y_col = _parse_binary(df["L11_COLLECTIVE_ACTION"])
    y_eco = _parse_binary(df["L20_ECON_IMPACT_SEVERITY"])

    # Mã nguồn (chỉ dùng làm mục tiêu đối nghịch GRL, KHÔNG làm đầu vào X)
    sources_str = df["SOURCE_PLATFORM"].fillna("UNKNOWN").astype(str).values
    unique_sources, source_ids = np.unique(sources_str, return_inverse=True)

    # Trọng số độ tin cậy bản ghi w_i & nhóm phụ thuộc
    sample_weights = _parse_reliability_weights(df)
    groups = _build_dependence_groups(df)

    # Trích xuất dữ liệu đầu vào sạch (KHÔNG có SOURCE_PLATFORM, L03, L04, L11, L20, quote, reason)
    texts = df["TEXT_FOR_CODING"].fillna("").astype(str).values
    X_num_raw = np.column_stack([
        pd.to_numeric(df[c], errors="coerce").fillna(0.0).values.astype(np.float32)
        for c in NUMERIC_11_COLS
    ])
    X_cat_raw = df[CAT_COLS].fillna("MISSING").astype(str).values

    tier_counts = {int(k): int(v) for k, v in zip(*np.unique(y_ev4, return_counts=True))}
    print(f"Tổng bản ghi: {len(df)} | Số nhóm phụ thuộc: {len(np.unique(groups))} | Số nguồn: {len(unique_sources)}")
    print(f"Chế độ nhãn 4 tầng: {ev_mode} -> Phân bố lớp {tier_counts}")
    print(f"Tỷ lệ dương tính -> y_app: {y_app.sum()} ({y_app.mean()*100:.2f}%), y_col: {y_col.sum()}, y_eco: {y_eco.sum()}")

    return {
        "texts": texts,
        "X_num_raw": X_num_raw,
        "X_cat_raw": X_cat_raw,
        "y_app": y_app,
        "y_ev4": y_ev4,
        "y_col": y_col,
        "y_eco": y_eco,
        "source_ids": source_ids,
        "source_names": unique_sources,
        "sources_str": sources_str,
        "sample_weights": sample_weights,
        "groups": groups,
    }


# ==========================================
# 3. BỘ XỬ LÝ ĐẶC TRƯNG CHỐNG RÒ RỈ (FIT STRICTLY TRONG FOLD TRAIN)
# ==========================================
class FoldFeatureProcessor:
    def __init__(self, svd_dim: int = 64, random_state: int = 2026):
        self.tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.98,
            max_features=12000,
            sublinear_tf=True,
        )
        self.svd = TruncatedSVD(n_components=svd_dim, random_state=random_state)
        self.scaler_text = StandardScaler()
        self.scaler_num = StandardScaler()
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    def fit_transform(self, texts, X_num, X_cat) -> np.ndarray:
        X_tfidf = self.tfidf.fit_transform(texts)
        n_comp = min(self.svd.n_components, max(2, X_tfidf.shape[1] - 1))
        self.svd.n_components = n_comp
        X_svd = self.scaler_text.fit_transform(self.svd.fit_transform(X_tfidf))
        X_num_s = self.scaler_num.fit_transform(X_num)
        X_cat_s = self.ohe.fit_transform(X_cat)
        return np.hstack([X_svd, X_num_s, X_cat_s]).astype(np.float32)

    def transform(self, texts, X_num, X_cat) -> np.ndarray:
        X_svd = self.scaler_text.transform(self.svd.transform(self.tfidf.transform(texts)))
        X_num_s = self.scaler_num.transform(X_num)
        X_cat_s = self.ohe.transform(X_cat)
        return np.hstack([X_svd, X_num_s, X_cat_s]).astype(np.float32)


# ==========================================
# 4. KIẾN TRÚC PYTORCH: GRL + SE-MTL (NÂNG CẤP TỪ DEEPMTL 192-128-RES128-64)
# ==========================================
class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha: float):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class ResidualBlock(nn.Module):
    def __init__(self, dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.block(x)


class SEMTLModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_sources: int = 9,
        use_grl: bool = True,
        use_evidence_head: bool = True,
        use_uncertainty_loss: bool = True,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.use_grl = use_grl
        self.use_evidence_head = use_evidence_head
        self.use_uncertainty_loss = use_uncertainty_loss

        # Shared Backbone (192 -> 128 -> Res(128) -> 64)
        self.fc1 = nn.Sequential(nn.Linear(input_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout))
        self.fc2 = nn.Sequential(nn.Linear(192, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout))
        self.res = ResidualBlock(128, dropout=dropout)
        self.fc3 = nn.Sequential(nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU())

        # Module 2: Task Heads
        self.head_app = nn.Linear(64, 4 if use_evidence_head else 1)
        self.head_col = nn.Linear(64, 1)
        self.head_eco = nn.Linear(64, 1)

        # Module 1: Source-Aware Adversarial Discriminator
        if use_grl:
            self.domain_disc = nn.Sequential(
                nn.Linear(64, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(32, n_sources),
            )

        # Module 3: Kendall Homoscedastic Task Uncertainty Log-Variances (s_t = log(sigma_t^2))
        if use_uncertainty_loss:
            self.log_vars = nn.Parameter(torch.zeros(3))

    def forward(self, x, alpha: float = 1.0):
        h = self.fc3(self.res(self.fc2(self.fc1(x))))
        out_app = self.head_app(h)
        out_col = self.head_col(h).squeeze(-1)
        out_eco = self.head_eco(h).squeeze(-1)
        out_dom = self.domain_disc(GradientReversalFunction.apply(h, alpha)) if self.use_grl else None
        return out_app, out_col, out_eco, out_dom


def compute_focal_ce_per_sample(logits, targets, class_weights, gamma: float = 2.0):
    ce = F.cross_entropy(logits, targets, weight=class_weights, reduction="none")
    pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
    return ((1.0 - pt) ** gamma) * ce


def compute_weighted_bce_per_sample(logits, targets, pos_weight_val: float):
    pw = torch.tensor(pos_weight_val, dtype=logits.dtype, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, targets.float(), pos_weight=pw, reduction="none")


# ==========================================
# 5. HUẤN LUYỆN & ĐÁNH GIÁ 5-FOLD STRATIFIED GROUP CV
# ==========================================
def find_best_f1_threshold(y_true, y_prob):
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 91):
        preds = (y_prob >= th).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(y_true, preds, average="binary", zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = f1, th
    return best_th


def train_one_fold(
    X_tr, y_app_tr, y_ev4_tr, y_col_tr, y_eco_tr, src_tr, w_tr,
    X_val, y_app_val, y_ev4_val,
    X_te,
    n_sources: int,
    use_grl: bool = True,
    use_evidence_head: bool = True,
    use_uncertainty_loss: bool = True,
    lambda_adv: float = 0.20,
    alpha_max: float = 0.50,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.25,
    patience: int = 7,
    seed: int = 2026,
):
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SEMTLModel(
        input_dim=X_tr.shape[1],
        n_sources=n_sources,
        use_grl=use_grl,
        use_evidence_head=use_evidence_head,
        use_uncertainty_loss=use_uncertainty_loss,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Trọng số lớp tính nghiêm ngặt trên tập train của fold (capped at 10 như Grab_v3)
    def calc_pos_w(y_bin):
        pos = max(int(y_bin.sum()), 1)
        neg = max(len(y_bin) - pos, 1)
        return float(min(np.sqrt(neg / pos), 10.0))

    pw_app = calc_pos_w(y_app_tr)
    pw_col = calc_pos_w(y_col_tr)
    pw_eco = calc_pos_w(y_eco_tr)

    # Trọng số lớp cho Head 4 tầng (Focal CE)
    counts_4 = np.bincount(y_ev4_tr, minlength=4).astype(np.float32)
    cw_4 = np.where(counts_4 > 0, np.sqrt(len(y_ev4_tr) / np.maximum(counts_4, 1.0)), 1.0)
    cw_4 = np.clip(cw_4, 1.0, 10.0)
    class_weights_4 = torch.tensor(cw_4, dtype=torch.float32, device=device)

    # Trọng số bản ghi (tắt về 1.0 nếu use_uncertainty_loss=False)
    w_train_used = w_tr if use_uncertainty_loss else np.ones_like(w_tr, dtype=np.float32)

    ds_tr = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_app_tr, dtype=torch.long),
        torch.tensor(y_ev4_tr, dtype=torch.long),
        torch.tensor(y_col_tr, dtype=torch.long),
        torch.tensor(y_eco_tr, dtype=torch.long),
        torch.tensor(src_tr, dtype=torch.long),
        torch.tensor(w_train_used, dtype=torch.float32),
    )
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    X_te_t = torch.tensor(X_te, dtype=torch.float32, device=device)

    best_val_ap = -1.0
    best_state = None
    no_improve = 0

    for ep in range(epochs):
        model.train()
        p_prog = ep / max(epochs - 1, 1)
        alpha_p = alpha_max * (2.0 / (1.0 + np.exp(-10.0 * p_prog)) - 1.0)

        for bx, by_app, by_ev4, by_col, by_eco, bsrc, bw in loader:
            bx = bx.to(device)
            by_app = by_app.to(device)
            by_ev4 = by_ev4.to(device)
            by_col = by_col.to(device)
            by_eco = by_eco.to(device)
            bsrc = bsrc.to(device)
            bw = bw.to(device)
            bw_sum = torch.clamp(bw.sum(), min=1e-6)

            optimizer.zero_grad()
            out_app, out_col, out_eco, out_dom = model(bx, alpha=alpha_p)

            if use_evidence_head:
                l_app = (compute_focal_ce_per_sample(out_app, by_ev4, class_weights_4) * bw).sum() / bw_sum
            else:
                l_app = (compute_weighted_bce_per_sample(out_app.squeeze(-1), by_app, pw_app) * bw).sum() / bw_sum

            l_col = (compute_weighted_bce_per_sample(out_col, by_col, pw_col) * bw).sum() / bw_sum
            l_eco = (compute_weighted_bce_per_sample(out_eco, by_eco, pw_eco) * bw).sum() / bw_sum

            if use_uncertainty_loss:
                s = torch.clamp(model.log_vars, min=-4.0, max=4.0)
                loss_mtl = (
                    torch.exp(-s[0]) * l_app + 0.5 * s[0]
                    + torch.exp(-s[1]) * l_col + 0.5 * s[1]
                    + torch.exp(-s[2]) * l_eco + 0.5 * s[2]
                )
            else:
                loss_mtl = (l_app + l_col + l_eco) / 3.0

            if use_grl and out_dom is not None:
                loss_dom = F.cross_entropy(out_dom, bsrc)
                loss = loss_mtl + lambda_adv * loss_dom
            else:
                loss = loss_mtl

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        # Đánh giá trên internal validation để early stopping (KHÔNG chạm tập test)
        model.eval()
        with torch.no_grad():
            va_app, _, _, _ = model(X_val_t, alpha=0.0)
            if use_evidence_head:
                probs_4 = F.softmax(va_app, dim=-1).cpu().numpy()
                p_val = probs_4[:, 2] + probs_4[:, 3]
            else:
                p_val = torch.sigmoid(va_app.squeeze(-1)).cpu().numpy()

            val_ap = average_precision_score(y_app_val, p_val) if y_app_val.sum() > 0 else 0.0

        if val_ap > best_val_ap + 1e-4:
            best_val_ap = val_ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        # Lấy ngưỡng tối ưu trên internal validation (không rò rỉ từ tập test)
        va_app, _, _, _ = model(X_val_t, alpha=0.0)
        if use_evidence_head:
            va_p4 = F.softmax(va_app, dim=-1).cpu().numpy()
            va_p_app = va_p4[:, 2] + va_p4[:, 3]
        else:
            va_p_app = torch.sigmoid(va_app.squeeze(-1)).cpu().numpy()

        best_th = find_best_f1_threshold(y_app_val, va_p_app) if y_app_val.sum() > 0 else 0.5

        # Dự đoán trên tập test của fold
        te_app, te_col, te_eco, _ = model(X_te_t, alpha=0.0)
        if use_evidence_head:
            te_p4 = F.softmax(te_app, dim=-1).cpu().numpy()
            p_app_te = te_p4[:, 2] + te_p4[:, 3]
        else:
            p_app_te = torch.sigmoid(te_app.squeeze(-1)).cpu().numpy()
            te_p4 = None
        p_col_te = torch.sigmoid(te_col).cpu().numpy()
        p_eco_te = torch.sigmoid(te_eco).cpu().numpy()

        learned_s = model.log_vars.detach().cpu().numpy().tolist() if use_uncertainty_loss else None

    return p_app_te, p_col_te, p_eco_te, te_p4, best_th, learned_s


def run_se_mtl_cv(
    bundle: dict,
    n_splits: int = 5,
    use_grl: bool = True,
    use_evidence_head: bool = True,
    use_uncertainty_loss: bool = True,
    lambda_adv: float = 0.20,
    alpha_max: float = 0.50,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 1e-3,
    dropout: float = 0.25,
    seed: int = 2026,
    verbose: bool = True,
):
    seed_everything(seed)
    n = len(bundle["y_app"])
    n_sources = len(bundle["source_names"])

    oof_app = np.zeros(n, dtype=np.float32)
    oof_col = np.zeros(n, dtype=np.float32)
    oof_eco = np.zeros(n, dtype=np.float32)
    oof_ev4 = np.zeros((n, 4), dtype=np.float32) if use_evidence_head else None
    oof_pred_bin = np.zeros(n, dtype=np.int64)
    fold_thresholds = []
    fold_log_vars = []

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold_idx, (tr_full_idx, te_idx) in enumerate(sgkf.split(bundle["texts"], bundle["y_app"], bundle["groups"])):
        # Tách 15% trong tr_full_idx (theo nhóm) làm internal validation cho early stopping & chọn ngưỡng
        inner_sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed + fold_idx)
        inner_tr_rel, inner_val_rel = next(
            inner_sgkf.split(
                bundle["texts"][tr_full_idx],
                bundle["y_app"][tr_full_idx],
                bundle["groups"][tr_full_idx],
            )
        )
        tr_idx = tr_full_idx[inner_tr_rel]
        val_idx = tr_full_idx[inner_val_rel]

        # CHỐNG RÒ RỈ: Chỉ fit TF-IDF, SVD, Scaler, OHE trên tr_idx
        proc = FoldFeatureProcessor(svd_dim=64, random_state=seed + fold_idx)
        X_tr = proc.fit_transform(bundle["texts"][tr_idx], bundle["X_num_raw"][tr_idx], bundle["X_cat_raw"][tr_idx])
        X_val = proc.transform(bundle["texts"][val_idx], bundle["X_num_raw"][val_idx], bundle["X_cat_raw"][val_idx])
        X_te = proc.transform(bundle["texts"][te_idx], bundle["X_num_raw"][te_idx], bundle["X_cat_raw"][te_idx])

        p_app_te, p_col_te, p_eco_te, te_p4, best_th, learned_s = train_one_fold(
            X_tr,
            bundle["y_app"][tr_idx],
            bundle["y_ev4"][tr_idx],
            bundle["y_col"][tr_idx],
            bundle["y_eco"][tr_idx],
            bundle["source_ids"][tr_idx],
            bundle["sample_weights"][tr_idx],
            X_val,
            bundle["y_app"][val_idx],
            bundle["y_ev4"][val_idx],
            X_te,
            n_sources=n_sources,
            use_grl=use_grl,
            use_evidence_head=use_evidence_head,
            use_uncertainty_loss=use_uncertainty_loss,
            lambda_adv=lambda_adv,
            alpha_max=alpha_max,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            dropout=dropout,
            seed=seed + fold_idx,
        )

        oof_app[te_idx] = p_app_te
        oof_col[te_idx] = p_col_te
        oof_eco[te_idx] = p_eco_te
        oof_pred_bin[te_idx] = (p_app_te >= best_th).astype(np.int64)
        if use_evidence_head and te_p4 is not None:
            oof_ev4[te_idx] = te_p4
        fold_thresholds.append(best_th)
        if learned_s is not None:
            fold_log_vars.append(learned_s)

        if verbose:
            f_ap = average_precision_score(bundle["y_app"][te_idx], p_app_te) if bundle["y_app"][te_idx].sum() > 0 else 0.0
            f_auc = roc_auc_score(bundle["y_app"][te_idx], p_app_te) if bundle["y_app"][te_idx].sum() > 0 else 0.0
            print(f"  Fold {fold_idx+1}/{n_splits} | test_n={len(te_idx)} (pos={bundle['y_app'][te_idx].sum()}) | AUC={f_auc:.4f} | AP={f_ap:.4f} | th={best_th:.2f}")

    # Tính chỉ số tổng hợp OOF
    auc_app = roc_auc_score(bundle["y_app"], oof_app)
    ap_app = average_precision_score(bundle["y_app"], oof_app)
    brier_app = brier_score_loss(bundle["y_app"], oof_app)
    prec, rec, f1, _ = precision_recall_fscore_support(bundle["y_app"], oof_pred_bin, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(bundle["y_app"], oof_pred_bin).ravel()

    ap_col = average_precision_score(bundle["y_col"], oof_col)
    ap_eco = average_precision_score(bundle["y_eco"], oof_eco)

    metrics = {
        "App_ROC_AUC": round(float(auc_app), 4),
        "App_PR_AUC": round(float(ap_app), 4),
        "App_Brier": round(float(brier_app), 5),
        "App_Precision": round(float(prec), 4),
        "App_Recall": round(float(rec), 4),
        "App_F1": round(float(f1), 4),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Col_PR_AUC": round(float(ap_col), 4),
        "Eco_PR_AUC": round(float(ap_eco), 4),
        "Mean_Threshold": round(float(np.mean(fold_thresholds)), 3),
    }

    return {
        "metrics": metrics,
        "oof_app": oof_app,
        "oof_col": oof_col,
        "oof_eco": oof_eco,
        "oof_ev4": oof_ev4,
        "oof_pred_bin": oof_pred_bin,
        "fold_log_vars": fold_log_vars,
    }


# ==========================================
# 6. CHẠY THỬ FULL SE-MTL KHI GỌI TRỰC TIẾP SCRIPT
# ==========================================
if __name__ == "__main__":
    OUTPUT_DIR = os.path.join("04_modeling_and_ablation", "outputs")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    bundle = load_and_prepare_dataset()
    print("\n--- Đang chạy thử Full SE-MTL (5-fold StratifiedGroupKFold, Source-Blind Input) ---")
    res = run_se_mtl_cv(
        bundle,
        n_splits=5,
        use_grl=True,
        use_evidence_head=True,
        use_uncertainty_loss=True,
        seed=2026,
        verbose=True,
    )

    print("\n=== KẾT QUẢ POOLED OOF — FULL SE-MTL (PROTOTYPE) ===")
    for k, v in res["metrics"].items():
        print(f"  {k:<16}: {v}")

    if res["fold_log_vars"]:
        mean_s = np.mean(res["fold_log_vars"], axis=0)
        mean_w = np.exp(-mean_s)
        print(f"  Kendall exp(-s_t) trung bình (App, Col, Eco): {np.round(mean_w, 3)}")

    np.save(os.path.join(OUTPUT_DIR, "oof_se_mtl_full.npy"), res["oof_app"])
    print(f"\nChạy thông không lỗi! Đã lưu dự đoán OOF tại: {os.path.join(OUTPUT_DIR, 'oof_se_mtl_full.npy')}")

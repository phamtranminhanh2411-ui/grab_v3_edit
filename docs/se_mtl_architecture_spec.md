# Technical Specification: SE-MTL (Source-Aware and Evidence-Aware Multi-Task Learning)

## 1. Architectural Upgrade Over Baseline DeepMTL
Baseline `DeepMTL` in `Grab_v3.docx` uses a shared backbone `192 -> 128 -> residual(128) -> 64` with three equal-weight binary heads ($\lambda_t = 1/3$). **SE-MTL** preserves this backbone for fair comparison while introducing three targeted modules to address source bias, conflated evidence tiers, and annotation uncertainty.

### Leak-Free Input Stream (Fitted Strictly Inside Each Training Fold)
For each record $i$, the input vector $x_i = [x_i^{\text{text}}, x_i^{\text{struct}}] \in \mathbb{R}^{d}$ concatenates:
- **Text representation ($x_i^{\text{text}} \in \mathbb{R}^{64}$):** Unigram–bigram TF-IDF (`min_df=3`, `max_df=0.98`, `max_features=12000`, `sublinear_tf=True`) reduced via 64-dimensional TruncatedSVD.
- **Structured representation ($x_i^{\text{struct}}$):** 11 standardised numeric grievance/ESG indicators (`L06–L10`, `L14–L19`) plus one-hot encoded `L02_STAKEHOLDER` and `L05_PRIMARY_GRIEVANCE`.
- **Source exclusion:** `SOURCE_PLATFORM` ($s_i \in \{1,\dots,K\}$, $K=9$) is **strictly excluded from $x_i$** and used only as the adversarial domain target during training.

### Shared Residual Backbone $E_{\theta}(x_i)$
$$h^{(1)}_i = \text{Dropout}\!\left(\text{GELU}\!\left(\text{LayerNorm}(W_1 x_i + b_1)\right)\right) \in \mathbb{R}^{192}$$
$$h^{(2)}_i = \text{Dropout}\!\left(\text{GELU}\!\left(\text{LayerNorm}(W_2 h^{(1)}_i + b_2)\right)\right) \in \mathbb{R}^{128}$$
$$h^{\text{res}}_i = h^{(2)}_i + \text{Dropout}\!\left(\text{GELU}\!\left(\text{LayerNorm}(W_{\text{res}} h^{(2)}_i + b_{\text{res}})\right)\right) \in \mathbb{R}^{128}$$
$$h_i = \text{GELU}\!\left(\text{LayerNorm}(W_3 h^{\text{res}}_i + b_3)\right) \in \mathbb{R}^{64}$$

---

## 2. Mathematical Formulation of the Three Modules

### Module 1: Source-Aware Domain-Adversarial Learning (Ganin et al., 2016)
To prevent $h_i$ from encoding platform artifacts, a source discriminator $D_{\psi}$ predicts the source category $s_i$ through a **Gradient Reversal Layer** $\mathcal{R}_{\alpha}(\cdot)$:
- **Forward pass:** $\mathcal{R}_{\alpha}(h_i) = h_i$
- **Backward pass:** $\frac{\partial \mathcal{R}_{\alpha}(h_i)}{\partial h_i} = -\alpha_p I$

Following Ganin et al. (2016), the adaptation factor $\alpha_p$ increases smoothly from $0$ to $\alpha_{\max}$ over training progress $p \in [0, 1]$:
$$\alpha_p = \alpha_{\max} \left(\frac{2}{1 + \exp(-\gamma p)} - 1\right), \quad \gamma = 10$$

The adversarial source-classification loss is cross-entropy:
$$\mathcal{L}_{\text{dom}} = \frac{1}{B} \sum_{i=1}^{B} \text{CE}\!\left(D_{\psi}(\mathcal{R}_{\alpha}(h_i)), \, s_i\right)$$

### Module 2: Hierarchical Evidence-Aware Multi-Task Heads
From the source-deconfounded representation $h_i$, three task heads are estimated jointly:
1. **Head 1 — 4-Tier Evidence Head ($f_{\text{ev}}$):** Outputs softmax probabilities $p_i^{\text{ev}} = (p_{i,0}, p_{i,1}, p_{i,2}, p_{i,3})$ over four ordered evidence classes:
   - Class $0$: `NO_SIGNAL / DISSATISFACTION_ONLY`
   - Class $1$: `EVENT_REPORTING` (third-party news/media reporting)
   - Class $2$: `CALL_OR_INTENT` (driver call or intention to withdraw)
   - Class $3$: `SELF_REPORTED_PARTICIPATION` (first-person participation)

   To address severe class imbalance, Head 1 uses class-weighted **Focal Cross-Entropy**:
   $$\ell_{\text{ev}}^{(i)} = -\beta_{y_i} (1 - p_{i, y_i})^{\gamma_f} \log(p_{i, y_i}), \quad \gamma_f = 2.0$$

   Hierarchical probabilities derived from $p_i^{\text{ev}}$ separate driver withdrawal from media amplification:
   $$p_i^{\text{driver-appoff}} = p_{i,2} + p_{i,3}, \qquad p_i^{\text{any-appoff}} = 1 - p_{i,0}$$
2. **Head 2 — Collective Action Head ($f_{\text{col}}$):** Binary sigmoid $\hat{y}_i^{\text{col}} = \sigma(w_{\text{col}}^T h_i + b_{\text{col}})$ trained with class-weighted BCE $\ell_{\text{col}}^{(i)}$ (pos-weight capped at $10$).
3. **Head 3 — Economic Impact Head ($f_{\text{eco}}$):** Binary sigmoid $\hat{y}_i^{\text{eco}} = \sigma(w_{\text{eco}}^T h_i + b_{\text{eco}})$ trained with class-weighted BCE $\ell_{\text{eco}}^{(i)}$.

### Module 3: Dual-Level Uncertainty-Weighted Loss (Kendall et al., 2018 + Annotation Reliability)
1. **Record-level annotation reliability weight $w_i \in [w_{\min}, 1]$:** Incorporates coder confidence $c_i \in [0, 1]$ (`L22_CODER_CONFIDENCE`), ambiguity flag $a_i \in \{0, 1\}$ (`L23_AMBIGUOUS`), and human-adjudication status:
   $$w_i = \begin{cases} 1.0, & \text{if record } i \text{ is human-adjudicated} \\ \text{clip}\!\left(c_i \cdot (1 - \delta a_i), \, w_{\min}, \, 1.0\right), & \text{otherwise} \end{cases}$$
   with default $\delta = 0.35$, $w_{\min} = 0.25$. Each mini-batch task loss is reliability-weighted:
   $$\mathcal{L}_t = \frac{\sum_{i=1}^{B} w_i \, \ell_t^{(i)}}{\sum_{i=1}^{B} w_i}, \quad t \in \{\text{ev}, \text{col}, \text{eco}\}$$
2. **Task-level homoscedastic uncertainty weighting (Kendall et al., 2018):** Instead of fixed $\lambda_t = 1/3$, learnable log-variance parameters $s_t = \log \sigma_t^2$ automatically balance task scales:
   $$\mathcal{L}_{\text{MTL-Unc}} = \sum_{t \in \{\text{ev}, \text{col}, \text{eco}\}} \left( e^{-s_t} \mathcal{L}_t + \frac{1}{2} s_t \right)$$

### Combined Minimax Training Objective
$$\mathcal{L}_{\text{total}}(\theta, \phi, s, \psi) = \sum_{t \in \{\text{ev}, \text{col}, \text{eco}\}} \left( e^{-s_t} \mathcal{L}_t + \frac{1}{2} s_t \right) + \lambda_{\text{adv}} \mathcal{L}_{\text{dom}}$$
Because $\mathcal{R}_{\alpha}$ negates gradients flowing from $\mathcal{L}_{\text{dom}}$ into $E_{\theta}$, standard backpropagation solves the minimax saddle-point problem:
$$\min_{\theta, \phi, s} \; \max_{\psi} \; \mathcal{L}_{\text{MTL-Unc}}(\theta, \phi, s) - \lambda_{\text{adv}} \mathcal{L}_{\text{dom}}(\theta, \psi)$$

---

## 3. Mapping to the Five Ablation Variants (Task 3)

| Variant | Source-Aware GRL | 4-Tier Evidence Head | Uncertainty Weighting ($w_i, s_t$) | Purpose in Ablation Study |
| :--- | :---: | :---: | :---: | :--- |
| **V1. DeepMTL (Original)** | OFF | OFF (Binary head) | OFF ($w_i=1, \lambda_t=1/3$) | Direct baseline from `Grab_v3.docx` |
| **V2. SE-MTL w/o GRL** | OFF | ON | ON | Isolates cross-source gain from GRL |
| **V3. SE-MTL w/o Evidence-Head** | ON | OFF (Binary head) | ON | Isolates gain from separating 4 evidence tiers |
| **V4. SE-MTL w/o Uncertainty Weight** | ON | ON | OFF ($w_i=1, \lambda_t=1/3$) | Isolates calibration/AP gain from dual uncertainty |
| **V5. Full SE-MTL (Proposed)** | ON | ON | ON | Complete proposed architecture |

---

## 4. Key References to Add (Emerald-Harvard Format)
- Ganin, Y., Ustinova, E., Ajakan, H., Germain, P., Larochelle, H., Laviolette, F., Marchand, M. and Lempitsky, V. (2016), “Domain-adversarial training of neural networks”, *Journal of Machine Learning Research*, Vol. 17 No. 59, pp. 1–35.
- Kendall, A., Gal, Y. and Cipolla, R. (2018), “Multi-task learning using uncertainty to weigh losses for scene geometry and semantics”, *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, IEEE, Salt Lake City, UT, pp. 7482–7491, https://doi.org/10.1109/CVPR.2018.00781.
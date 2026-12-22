![PersisterScope](docs/assets/header_hero.png)

[English](./README.md) | 简体中文

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-0D9488.svg)](./LICENSE)

**PersisterScope** 用于分析混合细胞体系及患者活检样本的体外药敏筛查数据。在流式细胞术或高内涵显微成像药筛中，每个实验孔通常只记录两项汇总计数：总活细胞数（`n_all`）与某一表面标志物阳性细胞数（`n_gate`）。当两个及以上细胞亚群共用同一表面标志物时，截然相反的亚群存活率组合可以产生完全一致的孔内计数；而仅依赖处理后相对比例的模型又会丢失真实的细胞杀伤尺度。

本工具包将以下三类任务拆开建模：

1. **物理尺度存活率估计与先验投影**（`persisterscope.counts`、`persisterscope.retraction`）：利用同板未加药 DMSO 对照孔锚定零剂量边界（`r_k(d, 0) = 1`），通过复合双通道目标与负二项（NB）加条件 Beta-二项（BB）联合似然估计亚群存活率；引入外部生物学先验时，通过固定期望矩的广义 KL 投影保持已拟合孔内矩不变。
2. **多面体药敏排序认证与冲突检测**（`persisterscope.certification`）：基于 `SciPy HiGHS` 原对偶线性规划，在固定查询目标的前提下跨 `C_M`、`C_MS`、`C_MP`、`C_MSP` 四类嵌套假设集计算亚群对比上下界 `[L_q, U_q]`。区间跨零时输出不确定（弃权），约束互斥导致可行域为空时提取 Phase-I Farkas 对偶见证与精确单次 LP 最小膨胀倍数 `alpha*`。
3. **后续混合池规划与活检孔位挑选**（`persisterscope.planning`）：在细胞混合比例可调的共享响应场景下，利用一维平局带投影与二维凸包裁剪加速两步前瞻选样（`P2` / `Po`）；在细胞比例固定的临床活检药板上，基于秩-1 Sherman-Morrison 逆设计更新在实验测读前挑选选择性阈值附近的药孔批次（`S6`）。

此外，`persisterscope.translational` 与 `persisterscope.transcriptomics` 提供四项下游转化核算函数（双药 Bliss/McCormick 拮抗容忍度、10% FBS 培养基游离药物浓度换算、留一供者交叉验证的外周血灰区分流校准、纵向单细胞状态转换置信下界）以及去旁观者细胞混淆的 32 基因四通路岭回归工具。

详细公式推导、收敛与可辨识条件、输入表结构与命令行参数说明分别见 [`docs/mathematical_formulation.md`](./docs/mathematical_formulation.md)、[`docs/data_formats.md`](./docs/data_formats.md) 与 [`docs/cli_reference.md`](./docs/cli_reference.md)。问题反馈或合作交流请联系 `tylerlv@tencent.com` 或 `junwen@hku.hk`。

> **说明：** 本软件仅用于算法与生物学研究，不属于医疗器械，不可用于临床诊断或患者用药决策。

## 框架概览

![PersisterScope Framework Overview](docs/assets/overview_full.png)

| 模块 | 主要接口 / CLI | 输入数据 | 功能与适用边界 |
| :--- | :--- | :--- | :--- |
| 双通道计数建模 | `ZeroDoseCountMIL`<br>`persisterscope fit-counts` | 整数计数 `(n_all, n_gate)`、基线比例 `pi`、DMSO 对照孔 | 解析梯度复合双通道目标（门控/总保留 MSE、双分室 Smooth-L1、选择性窗口边界损失及 NB+BB NLL）与供者级 Student-t 预测区间。 |
| 固定矩 KL 收缩 | `retract_kl_constant_moment`<br>`persisterscope retract-kl` | 基础预测 `r_base`、先验对数偏移 `delta`、`pi_dmso`、`b_gate` | 保持 `A_p r* = A_p r_base` 的双乘子广义 I-投影，以及支持上界盒约束 `0 <= r_k <= r_max` 的观测矩投影 `retract_onto_observed_moments`。 |
| 多面体上下界认证 | `PolyhedralCertifier`<br>`persisterscope certify` | 观测权重矩阵 `A`、读数 `y`、误差半宽 `h` | 在同一目标池或加权跨池均值上跨 `C_M`、`C_MS`、`C_MP`、`C_MSP` 计算向外弱对偶区间 `[L_q, U_q]`、翻转半径 `h_crit` 及精确 LP 膨胀系数 `alpha*`。 |
| 两步混合池规划 | `TwoStepProjectionPlanner`<br>`persisterscope plan-pools` | 已测历史、候选混合池、目标对比向量 | 精确共享几何（`eps = 0`）下的 1D 平局带投影 + 分段 CDF 求积（`split8`）；`K <= 5` 时启用 2D 凸包切片，`K > 5` 时回退至 HiGHS 线性规划。 |
| 活检批次选孔 | `BoundaryActiveSelector`<br>`persisterscope select-wells` | 候选药物特征 `v_j`、先验 `(mu_j, sd_j)`、选孔预算 | 测读前批次选孔（`S6`），优先覆盖阈值 `tau` 附近的候选药孔；测读后的全板补全与预测区间由 `persisterscope.counts` 独立完成。 |
| 转化边界核算 | `persisterscope.translational`<br>`audit-pk`, `plasticity-bound` | 多浓度响应、血浆 `(C_max, f_u)`、外周血/骨髓评分、分态细胞数 | Bliss/McCormick 联合包络、10% FBS 游离浓度过滤、LODO 外周血灰区校准及 Clopper-Pearson 状态转换下界 `L_{1-alpha}(s; g_max)`。 |
| 32 基因 RNA 评分 | `TranscriptomicDistiller`<br>`persisterscope score-rna` | 32 个通路基因的对数标准化表达矩阵 | 拟合去混淆四通路岭回归权重，或调用 AML 维奈克拉参考权重评分（默认每个多基因模块至少匹配 3 个有效基因，支持参考队列标准化器单样本外推）。 |

## 安装

进入仓库目录后通过 `pip` 安装：

```bash
cd PersisterScope
pip install -e .
```

如需使用 PyTorch FP64 集合解码器模块或 `pytest` 测试运行器，可一并安装可选依赖：

```bash
pip install -e ".[torch,dev]"
```

也可通过 Conda 或 Docker 构建运行环境：

```bash
# Conda
conda env create -f environment.yaml
conda activate persisterscope

# Docker
docker build -t persisterscope:latest -f docker/Dockerfile .
docker run --rm persisterscope:latest persisterscope --help
```

## 模块说明与快速示例

[`examples/`](./examples/) 目录下包含 5 个配套示例脚本及 `examples/data/` 模拟测试数据。以下所有代码均可在仓库根目录下直接复制运行。

### 1. 对照孔基线校准与双通道计数拟合

![Dual-Channel Count Learning](docs/assets/module1_dual_channel_counts.png)

`VehicleBaselineCalibrator` 从 `c = 0` 的 DMSO 对照孔估计各样本未处理细胞产量 `lambda_0`、培养漂移参数 `delta_drift` 与各亚群表面标志物阳性率 `b_gate`（当基线组分跨度不足以支撑局部可辨识秩 `2K - 1` 时会显式发出告警）。`ZeroDoseCountMIL` 采用解析梯度最小化复合双通道损失；其中 `r_k(d, 0) = 1` 由浓度基函数 `phi_l(0) = 0` 精确保证，`optimizer_converged` 用于确认 L-BFGS-B 数值优化收敛。

```bash
persisterscope fit-counts --input examples/data/plate_counts_demo.csv
```

```python
import persisterscope as ps

fit_summary = ps.fit_plate_counts_table("examples/data/plate_counts_demo.csv", latent_dim=8)
cal = fit_summary["calibration"]

print("拟合样本数:", len(fit_summary["specimen_ids"]))
print("优化器是否收敛:", fit_summary["optimizer_converged"])
print("各亚群估计门控率 b_gate:", cal.b_gate.round(3))
print("对照孔雅可比矩阵秩:", f"{cal.jacobian_rank}/{cal.required_jacobian_rank}")
print("零剂量最大偏差 |r_k(d, 0) - 1|:", fit_summary["max_zero_dose_deviation"])
```

### 2. 固定期望计数下的 KL 先验投影

![Constant-Moment KL Retraction](docs/assets/module2_kl_retraction.png)

给定基础存活率预测 `r_base` 与先验对数偏移 `delta_prior`，`retract_kl_constant_moment` 求解固定期望矩流形 `A_p r_star = A_p r_base` 上的广义 I-投影。若需在有界存活域 `[0, r_max]^K` 内（含零计数边界或坐标紧贴边界面情形）直接向实测双通道矩投影，可调用 `retract_onto_observed_moments(..., r_max=1.5)`。

```bash
persisterscope retract-kl \
  --r-base 0.42,0.58,0.91 \
  --delta -0.65,0.65,0.00 \
  --pi 0.45,0.30,0.25 \
  --b-gate 0.93,0.86,0.04
```

```python
import numpy as np
import persisterscope as ps

r_base = np.array([0.42, 0.58, 0.91])
pi_dmso = np.array([0.45, 0.30, 0.25])
b_gate = np.array([0.93, 0.86, 0.04])

res = ps.retract_kl_constant_moment(
    r_base=r_base,
    delta_prior=np.array([-0.65, 0.65, 0.0]),
    pi_dmso=pi_dmso,
    b_gate=b_gate,
)
print("status:", res.status, "converged:", res.converged)
print("r_star:", res.r_star.round(4))
print("moment_linf_residual:", res.moment_linf_residual)
```

`KLRetractionResult` 主要返回字段：
- `converged`、`status`：布尔收敛标记与求解模式（`converged_interior`、`converged_box_boundary`、`converged_zero_boundary` 等）。
- `r_star`：投影后的亚群存活率向量 `(K,)`。
- `lambda_star`：最优拉格朗日对偶乘子 `(lambda_1, lambda_2)`。
- `moment_linf_residual`：投影前后期望矩的最大绝对误差 `max |A_p r_star - A_p r_base|`。

### 3. 多面体药敏排序上下界与 Farkas 冲突检测

![Polyhedral Certification](docs/assets/module3_polyhedral_certification.png)

`PolyhedralCertifier` 在四类嵌套假设集下求解线性对比目标 `c_q^T r - offset` 的最坏上下界：单混合池测量（`C_M`）、有界跨混合池共享（`C_MS`）、单混合池加显式先验上下界（`C_MP`）及三者交集（`C_MSP`）。四类假设集始终评估同一个查询目标（`target_pool_index=p*` 指定第 `p*` 个样本池，`target_pool_index=None` 指定跨池加权均值），因此加入相容的跨池共享或先验约束满足区间嵌套包含关系（`L_inner >= L_outer`、`U_inner <= U_outer`），不会因切换目标对象而导致认证方向反转。

```bash
persisterscope certify \
  --input examples/data/mixture_pools_demo.json \
  --assumption-set C_MS \
  --target-pool 0 \
  --sharing-eps 0.055
```

```python
import numpy as np
import persisterscope as ps

pool_a = ps.MixturePoolObservation(
    pool_id="pool_balanced",
    operator=np.array([[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.0, 0.0]]),
    y_obs=np.array([0.60, 0.25]),
    half_width=np.array([0.02, 0.02]),
)
pool_b = ps.MixturePoolObservation(
    pool_id="pool_state0_enriched",
    operator=np.array([[0.65, 0.10, 0.15, 0.10], [0.65, 0.10, 0.0, 0.0]]),
    y_obs=np.array([0.4225, 0.2375]),
    half_width=np.array([0.02, 0.02]),
)

query = ps.LinearQuery(name="r_0_minus_r_1", contrast=np.array([1.0, -1.0, 0.0, 0.0]), margin=0.0)
cert = ps.PolyhedralCertifier(num_states=4, r_max=1.5).certify_query(
    [pool_a, pool_b], query, ps.AssumptionSet.C_MS, target_pool_index=0, sharing_eps=0.055
)
assert cert.lower_bound is not None and cert.upper_bound is not None
print(cert.state.value, (round(cert.lower_bound, 3), round(cert.upper_bound, 3)), cert.critical_flip_radius)
```

`ContrastCertificate` 主要返回字段：
- `state`：判定状态，取值为 `certified_positive`、`certified_negative`、`uncertified_abstained`、`incompatible_conflict` 或 `solver_unresolved`。
- `lower_bound`、`upper_bound`：经原始可行性与向外弱对偶双重校验的上下界 `[L_q, U_q]`（不可行或求解器未决时为 `None`）。
- `has_verified_positive_witness`、`has_verified_negative_witness`：是否同时存在严格跨过正负无差异带的可行原始解见证，用于区分真实双向模糊与保守弃权。
- `critical_flip_radius`、`min_feasibility_eps`：`C_MS`/`C_MSP` 下使认证区间触及无差异带的最小翻转半径 `h_crit`（在 `eps = 0` 可行时定义）及最小可行半径。
- `farkas_witness`：`incompatible_conflict` 时返回冲突约束标签、同一归一化基准下的不等式乘子 `measurement_weights` 与等式乘子 `equality_weights`（可通过 `verify_farkas_conflict_witness` 免求解器独立复算矛盾裕量），以及单次精确 LP 求得的 `min_inflation_alpha`（当冲突约束半宽全为 `0` 时为 `None`）。

### 4. 两步前瞻实验规划（`P2` / `Po`）

![Rolling Two-Step Planning](docs/assets/module4_twostep_planning.png)

在共享亚群响应几何（`eps = 0`）下，对于尚未跨出无差异带的对比目标，`TwoStepProjectionPlanner` 支持自适应两步投影（`P2`）、开环两步投影（`Po`）、预算点加权单步（`Pw`）与单位成本单步（`P1`）。若所有查询在当前观测历史下均已完成认证，`selected_action_id` 返回 `None`（`selected_index = -1`）。当亚群数 `K <= 5` 时，`use_2d_hull=True` 通过顶点切片与二维单调链凸包消去内层线性规划调用；当 `K > 5` 时自动切换回 HiGHS 线性规划求解。

```bash
persisterscope plan-pools \
  --input examples/data/mixture_pools_demo.json \
  --policy P2 \
  --budget 4
```

```python
import numpy as np
import persisterscope as ps

history = ps.MixturePoolObservation(
    pool_id="initial_screen",
    operator=np.array([[0.25, 0.25, 0.25, 0.25], [0.23, 0.22, 0.01, 0.01]]),
    y_obs=np.array([0.575, 0.242]),
    half_width=np.array([0.025, 0.020]),
)
candidates = [
    ps.CandidatePool("mix_A", np.array([0.55, 0.15, 0.20, 0.10]), half_width=0.024, noise_sd=0.012, cost=2),
    ps.CandidatePool("mix_B", np.array([0.15, 0.55, 0.20, 0.10]), half_width=0.024, noise_sd=0.012, cost=2),
    ps.CandidatePool("mix_C", np.array([0.30, 0.30, 0.20, 0.20]), half_width=0.035, noise_sd=0.018, cost=1),
]
queries = [ps.LinearQuery("r_0_minus_r_1", np.array([1.0, -1.0, 0.0, 0.0]))]

planner = ps.TwoStepProjectionPlanner(num_states=4, use_2d_hull=True)
decision = planner.select_next_experiment(history, candidates, queries, remaining_budget=4, policy="P2")
print("选定混合池:", decision.selected_action_id, "各候选得分:", decision.candidate_scores.round(4))
```

### 5. 原代活检固定组分批次选孔（`S6`）

![Sparse Biopsy Well Selection](docs/assets/module5_biopsy_and_pool_audit.png)

当患者活检样本细胞比例固定且需一次性完成加药铺板时，`BoundaryActiveSelector` 在测读前顺序更新正则化逆设计矩阵，把有限孔位优先分配给靠近选择性边界 `threshold` 的候选药物。`BoundaryActiveSelector` 的输出边界为待测药孔编号与采集得分；完成实验测读后的全板响应补全与预测区间由 `ZeroDoseCountMIL` 和 `DonorPredictionIntervalCalibrator` 计算。

```bash
persisterscope select-wells \
  --input examples/data/biopsy_candidates_demo.csv \
  --budget 4 \
  --threshold 0.16
```

```python
import numpy as np
import persisterscope as ps

selector = ps.BoundaryActiveSelector(threshold=0.16, ridge_lambda=0.12, exploration_beta=0.35)
batch = selector.select_batch(
    drug_embeddings=np.eye(6, 4),
    prior_means=np.array([0.165, 0.152, 0.020, 0.410, 0.158, -0.050]),
    prior_sds=np.array([0.09, 0.09, 0.05, 0.06, 0.10, 0.05]),
    budget=2,
    candidate_ids=["DrugA", "DrugB", "DrugC", "DrugD", "DrugE", "DrugF"],
)
print("选定药孔:", batch["selected_ids"])
```

### 6. 临床转化边界与纵向状态转换下界

![Translational Guardrails](docs/assets/module6_translational_guardrails.png)

`persisterscope.translational` 包含四个独立核算工具：
- `mccormick_combination_tolerance`：由单药区间计算 Bliss 独立基线下的双线性包络（`guaranteed_under_bliss_independence`）与临界拮抗倍数 `exp(Gamma*)`。
- `unbound_media_fraction` 与 `audit_dose_windows`：根据人血浆游离药物比例 `fu_plasma` 换算含血清培养基（默认 10% FBS，`serum_fraction=0.10`）中的游离药物比例 `fu_media`，区分次最大优选剂量 `optimal_submaximal_dose`（`< c_max`）与最低选择性剂量 `lowest_selective_dose`，并检验 `c* * fu_media <= fu_plasma * cmax_plasma`。
- `BloodFirstGreyZoneCalibrator`：围绕外周血药敏阈值校准对称灰区宽度，并提供 `evaluate_leave_one_donor_out` 留一供者交叉验证（当 100% 样本转入骨髓复检时，`direct_blood_concordance` 返回 `None`）。
- `conditional_plasticity_lower_bound`：针对破坏性时间序列单细胞抽样，在给定总存活率下界 `s` 与单细胞最大分裂倍数 `g_max` 时计算真实状态转换比例的 `(1 - alpha)` Clopper-Pearson 下界 `L_{1-alpha}(s; g_max)`。

```bash
persisterscope audit-pk \
  --drug Venetoclax \
  --doses 0.01,0.05,0.25,1.0,5.0 \
  --mal-mean 0.88,0.60,0.36,0.24,0.18 \
  --mal-se 0.03,0.03,0.03,0.02,0.02 \
  --healthy-mean 0.96,0.93,0.90,0.85,0.70 \
  --healthy-se 0.02,0.02,0.02,0.02,0.03 \
  --cmax-plasma 3.40 \
  --fu-plasma 0.01

persisterscope plasticity-bound \
  --baseline-counts 640,290,65,5 \
  --treated-counts 100,175,245,380 \
  --survival-floor 0.22 \
  --max-expansion 1.0
```

### 7. 32 基因四通路转录组权重拟合与评分

![Transcriptomic Transfer](docs/assets/module7_rna_molecular_transfer.png)

`TranscriptomicDistiller` 先从双通道药敏读数中扣除未加门控的非恶性旁观者细胞贡献（`deconfound_two_compartment_retention` 或 `compute_mil_kl_malignant_targets`），再基于 32 个通路基因拟合四模块岭回归权重；`score_frozen_persisterscope` 调用内置参考权重计算样本得分（默认要求每个多基因模块至少匹配 3 个非零方差基因，传入 `require_complete_panel=True` 时要求全部 32 个基因齐全）。

> **适用范围与可辨识性说明：** 上图右侧较窄的绿色区间（`Total malignant retention`）与较宽的蓝色区间（`Substate contrast`）对应定理 1.3 的多面体宽度对比（`audit_retained_mass_widths`）：当两类恶性亚群的门控阳性率显著高于健康旁观者细胞（`b_1, b_2 >> b_3`）时，双通道计数对恶性细胞总保留质量的约束远紧于恶性亚群内部差值（严格代数恒等仅在 `b_1 = b_2 != b_3` 时成立）。与这一双矩几何机制相符，在内置 AML 维奈克拉参考拟合中可以实测观察到：三态 MIL 加精确 KL 投影（`MIL_Plus_KL`）与门控校正二分室扣除（`Direct_2Comp`）拟合出的总恶性耐受四通路权重高度共线（余弦相似度 `0.9999995`），同时体块 RNA 评分仅反映总恶性保留负担而非亚群内部对比。若需对单个外部样本（`n_samples = 1`）做冻结标准化评分，请先在参考队列上调用 `fit_cohort_gene_standardizer` 并传入 `reference_gene_stats`。

```bash
persisterscope score-rna \
  --input examples/data/bulk_rna_32gene_demo.csv \
  --mode MIL_Plus_KL
```

## 目录结构

```text
PersisterScope/
├── docs/
│   ├── assets/                     # 模块流程与几何原理示意图
│   ├── mathematical_formulation.md # 模型公式、定理条件与理论引证
│   ├── data_formats.md             # CSV 与 JSON 输入字段说明
│   └── cli_reference.md            # 命令行参数说明
├── examples/
│   ├── data/                       # 用于验证接口的模拟 CSV/JSON 数据
│   ├── 01_count_model_and_kl_retraction.py
│   ├── 02_polyhedral_certification_and_farkas.py
│   ├── 03_two_step_experiment_planning.py
│   ├── 04_sparse_biopsy_well_selection.py
│   └── 05_translational_guardrails_and_rna_score.py
├── persisterscope/
│   ├── counts.py                   # NB + BB 双通道计数模型、解析梯度与预测区间
│   ├── retraction.py               # 无界与盒约束固定矩 KL 投影求解器
│   ├── certification.py            # 目标不变量 HiGHS 原对偶认证与 Farkas 诊断
│   ├── planning.py                 # 1D 平局带投影、2D 凸包两步规划与 S6 选孔
│   ├── translational.py            # 联合包络、游离血药浓度、LODO 分流与可塑性下界
│   ├── transcriptomics.py          # 32 基因四通路标准化与岭回归拟合
│   └── cli.py                      # 命令行入口
└── tests/                          # 单元与红队回归测试（兼容 pytest 与标准库 unittest）
```

## 运行测试

```bash
pytest -v
# 或无需安装 pytest，直接使用 Python 标准库 unittest：
python -m unittest discover -s tests -v
```

## 开源许可

本项目基于 [Apache License 2.0](./LICENSE) 发布。

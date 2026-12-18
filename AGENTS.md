# rxnrlvr 项目开发与科研规范（Clean-Room Rewrite）

`rxnrlvr` 是面向**开放世界单端零标注量子可验证强化学习（Single-Ended Quantum RLVR）、多通道物理搜索自博弈与非统计反应动力学**的全新独立代码库。

## 1. 洁净重写与参考边界

- 本仓库为**全新独立代码库**（`/home/lhshen/rxnrlvr`），不依赖、不导入、不修改原 `/home/lhshen/xtbflow`、`saddlerl` 或 `prior_work_package` 中的任何历史代码；上述材料仅作只读科学参考。
- 严禁沿用 `Nexus*` 命名、严禁引入历史兼容层或硬编码任何私有路径（如 `/home/jzzeng/...`、`/data/jzzeng/...`）。
- 当前活跃里程碑为 GitHub Milestone **`v3: Self-Improving Physical Search (A-F MDE)`**（Issues **`#9`–`#13`**，门禁 **`Gate V3-G0`–`V3-G3`**）；上一代 `v2: Single-Ended Quantum RLVR`（Issues `#1`–`#8`）已于 `d4b5de4` 关闭归档。**不设日历时间线，仅按硬算力配额与科学门禁推进**。

## 2. 执行环境与存储约定（`n2` / `node2`）

- 本地开发机仅用于设计、编写代码与轻量 CPU/mock 单测；所有真实公开数据计算、SFT/RLVR 训练、量子验证、黑箱杂化 DFT 审计与 QCT 轨迹均在 `n2`（4× NVIDIA RTX PRO 6000 Blackwell `gpu:pro6000:4`、192 CPU、~500 GiB RAM，无外网 HTTPS）执行。
- **本地零依赖预检（推 `n2` 前必跑）**：`python3 scripts/check_rxnrlvr_static.py`（纯标准库，兼容 Python 3.10，检查语法、`OMP_NUM_THREADS` 置顶顺序、`QC_NO_TORCH_MODULES` 无顶层 `torch` 导入［含 `src/rxnrlvr/generativeqc_oracle.py`］、函数关键字参数、`MoleculeInput` 显式 `charge`/`uhf`、`verify_finite_difference` 键名 `n_calls`、以及 `is_index1_saddle` 与 `converged` 联合门控）。
- **远端仓库**：`origin` 为私有仓库 `git@github.com:jinzhezenggroup/rxnrlvr.git`（https://github.com/jinzhezenggroup/rxnrlvr）；不要将 `rxnrlvr` 改动推回已过时的 `xtbflow` 仓库。
- **存储路径与冻结数据（`v3`）**：
  - 所有数据集、缓存、模型检查点与运行日志必须存放在 `/data/lhshen/rxnrlvr/` 或复用只读 `/data/lhshen/xtbflow-v2/frozen/`（`/data` 可用 ~48 TiB，严禁往 `/` 根分区写入大文件）；仓库仅提交源码、测试、清单（URL / SHA-256 / 零重叠审计）与 JSON 证据报告。
  - **冻结 `v3` 自由基划分**（`/data/lhshen/rxnrlvr/frozen_v3/`，清单见 `manifests/v3_radical_splits_v1.json` 与 `manifests/v3_bh9_04_external_ood_manifest.json`，四向零重叠已通过）：
    - `v3_radical_rl_pool.npz`（World B，`RDB7-Rad` Option I）：`47` 个唯一自由基母体；
    - `v3_radical_blind_test.npz`（World C，`RDB7-Rad` Option I）：`32` 个唯一自由基母体（与 `v2` `bh9_rl_pool`、`BH9_01`、`dev15`、World A 零分子式/家族重叠）；
    - `dev_hypothesis_radicals.npz`（`dev15`，`v2` 已评估 `bh9_blind_test` 自由基）：`15` 个；
    - `v3_bh9_04_external_ood.npz`（独立外部 OOD 切片，未见 `BH9_04` HAT 自由基）：`10` 个；
    - `quarantined_cyclo70_bimolecular.npz`（**`CYCLO70` 双分子隔离池**）：`54` 个，严格隔离（`0` 条准入 `v3` 单分子自由基池）。
- **`tblite` 性能红线**：在 `n2`（192 核）运行 `tblite` 时**必须**固定 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`，通过多进程（`spawn` 进程池）做分子级并行；`tblite` 电子温度参数以 Hartree（`T_K * 3.1668115634556e-6`）传入。
- **已核验后端状态（2026-12-18）**：
  - **`tblite 0.7.0` GFN2-xTB**（`xtbflow` 环境）：开壳层 `spin-polarization=1.0`，FD 误差 `9.98e-8 Eh/bohr`；通过 `save-integrals=1` 计算真实 `<S²>`（`docs/evidence/v3_0_tblite_s2_check.json` PASS：`H2O=0.0`、`OH•_eq=0.7531`、`OH•_stretched=0.9507`、`CH3•_eq=0.7614`；缺失/未收敛时保持 `NaN`，严禁静默填 `0.0`）。
  - **`AIMNet2`**（`aimnet2_wb97m_d3`）：实测对自旋不敏感，严格门控 `supports_open_shell=False`，仅限闭壳层；子进程强制 `CUDA_VISIBLE_DEVICES=""`。
  - **`GPU4PySCF 1.8.1`**（`xtbflow-qc` 环境，**Track A**）：`ωB97X/def2-SVP`、`grid_level=2`，**`grid_response=True` 强制默认开启**（`grid_response=False` 导致 UKS `AssertionError` 与 RKS `7.36 cm⁻¹`；`True` 下 FD `4/4` PASS，解析 Hessian vs FD 误差 UKS `0.810 cm⁻¹`、RKS `1.652 cm⁻¹`；`wb97x-d` 未实现）。
  - **`GenerativeQC 0.1.0+cu129`**（`/data/lhshen/envs/rxnrlvr-gqc`，无 `torch`，**Track B**）：**解除历史隔离条款**；通过环境变量配置，运行必须设置 `LD_LIBRARY_PATH=/group/software/cuda-12.9.1/lib64` 与 `GENERATIVEQC_CUDA_AUTO_FETCH=0`。显式接口契约：坐标 **Bohr**、`multiplicity = uhf + 1`、`properties=("energy", "forces")`、`s2_expectation` 对开壳层返回 `None`。已核验固定 `v3` 方法为 **`PBE0-D3(BJ)/def2-SVP`**（CUDA AOT RKS/UKS E/F FD `4/4` PASS，`warm ≈ 0.48s` 小分子 / `3.98s` 11at；原生 C++ CPU 解析 Hessian 在 `OH•`/`H2O` 达 `0.040/0.022 cm⁻¹`；纯 CUDA 中心差分 Lanczos `m=12` 完成 `BH9_01_1TS` 全认证，与 Track A `TS RMSD = 0.0062 Å`、`|ΔE_rxn| = 0.258 kcal/mol`）。`v0.1.0+cu129` 预编译 wheel 实测能力边界：（1）`wb97x-uks` 缺少打包 CUDA 驻点 profile；（2）`wb97m-v` CPU Hessian 为单线程纯 Python VV10 双循环（`N=11–15` 达 `10^8–10^9` tiles，不可行）；（3）`pbe0-d3(bj)` 原生 CPU Hessian 为单核实现（11at `>1193s`，无 OpenMP 线程环境变量）；（4）CUDA 解析 Hessian 仅限源码编译期开启（`-DGENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=ON`，默认 `OFF`），预编译 wheel 中 `supported_second_order=[]`，纯 CUDA 调用解析 Hessian 严格快速失败（`0` 调用）。
  - `SC-Rxn-xTB-CC` / `xTBloom` / `GQC-Rxn-3c` 尚未安装于 `n2`，通过环境变量插槽预留。

## 3. 科学红线与防泄漏铁律

1. **显式电子态与物理单位**：所有接口显式声明 `charge`、`uhf`（`multiplicity - 1`）与单位（坐标 `Å`，内部原子单位标明 `_bohr`、能量 `Eh`、力 `Eh/bohr`）；缺失电荷或自旋的数据必须显式隔离，严禁静默默认中性单重态。
2. **零泄漏单端防火墙**：单端推理与单端 RLVR 仅允许输入反应物信息（`Z`、`r_coords_ang`、`b_r`、`charge`、`uhf`、仅由反应物计算的 `r_elec_cond`）。严禁传入 `p_coords_ang`、`ts_coords_ang`、`b_p` 或参考势垒；四向划分（World A / World B / World C / `dev15`）必须保持零重叠，`CYCLO70` 双分子样本严格隔离。
3. **同策略信用分配严格解耦与全失败零优势**：Flow-GRPO 群组相对优势严格计算在**未经任何 GAD/OptTS 精修的原始 SDE 采样**上；**全失败组优势必须精确为 `0.0`**（严禁对全负奖励做归一化放大噪声）。BE 引导 GAD 仅运行在独立异步支路，将验证通过的 `one_R` 精英写入按 `(reactant_id, channel_key)` 索引的多通道精英表并通过离策略 CFM 自蒸馏回策略。
4. **严格 `one_R` 门控与防单端模式坍塌**：必须强制 `one_R` 拓扑门控（**所有非 `verified_one_R` 终端奖励严格上限 `<= 0.0`**，`both_R` 与 `no_R` 及非有限势垒禁止正奖励）、规范通道键组内多样性衰减、多通道精英表、尺度均衡采样、解析 KL 与 T1x 中性锚点回放。
5. **精确连通性命名**：本地短程阻尼 SD + L-BFGS 端点验证统一命名为 **`bidirectional_endpoint_connectivity`**，**严禁**在代码、报告或论文中称为"完整双向 IRC"。
6. **双引擎独立审计四条铁律（Track A ∥ Track B，v3.2）**：
   - 独立配置、独立 `.track_lock.json` 磁盘缓存、独立预算账本与独立 JSON 证据报告；
   - **零跨引擎回退（Zero Cross-Fallback）**：任一引擎不支持或失败时必须直接失败并记账，严禁静默回退至另一引擎或差分近似；
   - **同队列双盲解码**：`#12` 盲测共享同一份冻结匿名候选队列 `v3_1_blind_dft_queue_anon.json`，在双轨 `v3_2_anon_verdicts_*.json` 均完成 SHA-256 锁定前，**严禁读取** `v3_1_arm_mapping_key.json`；
   - **严格非循环**：独立杂化 DFT 审计员严禁参与预训练、RLVR 奖励、早停或超参选择；**`#11` 阶段 DFT 调用必须精确为 `0`**；任何宣称方法有效的结论必须附带黑箱 DFT 指标、95% CI 与配对统计检验。
7. **不合并失败状态**：始终分账汇报 `clash`、`scf_fail`、`non_index1`、`index1_both_R`、`index1_no_R`、`verified_one_R`、`budget_exhausted`，所有重试与失败调用计入该阶段配额。

## 4. 5 项强制物理/数学不变量门禁

1. **$O(3)$ 等变、零质心与 `[v-]` Eckart 统一**：随机旋转与反射 + 平移下等变误差 `< 2e-5`，质心漂移 `< 1e-5`；虚频本征模式 `[v-]` 严格采用质量加权 Eckart 投影 `M^(±1/2)` 统一表示，并以符号不变损失 `L_mode` 监督。
2. **BE 电子守恒**：对称误差精确为 `0`，float64 零和投影漂移 `< 1e-15`。
3. **ODE–SDE 一致性**：`sample_sde` 与 `evaluate_sde_policy` 逐步对数概率差值 `< 1e-5`，$\theta=\theta_{\mathrm{ref}}$ 时解析 KL 精确为 `0`。
4. **Oracle 梯度资格**：接入 Lanczos / GAD / NVE QCT 前必须通过中心有限差分核验。
5. **无矩阵 Lanczos 谱对齐**：在解析双阱合成势上与全数值 Hessian 最低虚频误差 `< 1 cm^-1`（DFT 侧解析 Hessian vs FD `< 2 cm^-1`，Lanczos vs FD `< 5 cm^-1`）。

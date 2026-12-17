# rxnrlvr 项目开发与科研规范（Clean-Room Rewrite）

`rxnrlvr` 是面向**开放世界单端零标注量子可验证强化学习（Single-Ended Quantum RLVR）、多通道物理搜索自博弈与非统计反应动力学**的全新独立代码库。

## 1. 洁净重写与参考边界

- 本仓库为**全新独立代码库**（`/home/lhshen/rxnrlvr`），不依赖、不导入、不修改原 `/home/lhshen/xtbflow`、`saddlerl` 或 `prior_work_package` 中的任何历史代码；上述材料仅作只读科学参考。
- 严禁沿用 `Nexus*` 命名、严禁引入历史兼容层或硬编码任何私有路径（如 `/home/jzzeng/...`、`/data/jzzeng/...`）。
- 全部进度、预算上限与门禁以本仓库 GitHub Milestone `v2: Single-Ended Quantum RLVR`（Issues `#1`–`#8`，迁移自 `askusk521-cyber/xtbflow#211`–`#218`）为准；**不设日历时间线，仅按硬算力配额与科学门禁（Gate G0–G4）推进**。

## 2. 执行环境与存储约定（`n2` / `node2`）

- 本地开发机仅用于设计、编写代码与轻量 CPU/mock 单测；所有真实公开数据计算、SFT/RLVR 训练、量子验证、黑箱杂化 DFT 审计与 QCT 轨迹均在 `n2`（4× NVIDIA RTX PRO 6000 Blackwell `gpu:pro6000:4`、192 CPU、~500 GiB RAM）执行。
- **本地零依赖预检（推 `n2` 前必跑）**：`python3 scripts/check_rxnrlvr_static.py`（纯标准库，兼容 Python 3.10，检查语法、`OMP_NUM_THREADS` 置顶顺序、`xtbflow-qc` 无顶层 `torch` 导入、函数关键字参数、`MoleculeInput` 显式 `charge`/`uhf`、`verify_finite_difference` 键名 `n_calls`、以及 `is_index1_saddle` 与 `converged` 联合门控）。
- **远端仓库**：`origin` 为私有仓库 `git@github.com:jinzhezenggroup/rxnrlvr.git`（https://github.com/jinzhezenggroup/rxnrlvr）；不要将 `rxnrlvr` 改动推回已过时的 `xtbflow` 仓库。
- **存储路径**：所有数据集、缓存、模型检查点与运行日志必须存放在 `/data/lhshen/rxnrlvr/` 或复用只读 `/data/lhshen/xtbflow-v2/frozen/`（`/data` 可用 ~48 TiB，严禁往 `/` 根分区写入大文件）；仓库仅提交源码、测试、清单（URL / SHA-256 / 零重叠审计）与 JSON 证据报告。
- **`tblite` 性能红线**：在 `n2`（192 核）运行 `tblite` 时**必须**固定 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`，通过多进程（`spawn` 进程池）做分子级并行；`tblite` 电子温度参数以 Hartree（`T_K * 3.1668115634556e-6`）传入。
- **已核验后端状态（2026-12-14）**：
  - `tblite` GFN2-xTB（`xtbflow` 环境）：开壳层 `spin-polarization=1.0`，FD 误差 `9.98e-8 Eh/bohr`，可立即用于在线 RLVR 与奖励投机相边界对照。
  - `AIMNet2`（`aimnet2_wb97m_d3`）：实测对自旋不敏感，严格门控 `supports_open_shell=False`，仅限闭壳层；子进程强制 `CUDA_VISIBLE_DEVICES=""`。
  - `GPU4PySCF 1.8.1`（`xtbflow-qc` 环境）：`ωB97X/def2-SVP` 覆盖闭壳层/开壳层/阴离子，作为**严格非循环独立黑箱杂化 DFT 审计员**（`wb97x-d` 未实现）。
  - `SC-Rxn-xTB-CC` / `xTBloom` / `GQC-Rxn-3c` 尚未安装于 `n2`，通过环境变量插槽预留；`GenerativeQC` CUDA 半局域力继续隔离。

## 3. 科学红线与防泄漏铁律

1. **显式电子态与物理单位**：所有接口显式声明 `charge`、`uhf`（`multiplicity - 1`）与单位（坐标 `Å`，内部原子单位标明 `_bohr`、能量 `Eh`、力 `Eh/bohr`）；缺失电荷或自旋的数据必须显式隔离，严禁静默默认中性单重态。
2. **零泄漏单端防火墙**：单端推理与单端 RLVR 仅允许输入反应物信息（`Z`、`r_coords_ang`、`b_r`、`charge`、`uhf`、仅由反应物计算的 `r_elec_cond`）。严禁传入 `p_coords_ang`、`ts_coords_ang`、`b_p` 或参考势垒；盲测集与无标签 RL 池必须保持零重叠。
3. **同策略信用分配严格解耦**：Flow-GRPO 群组相对优势严格计算在**未经任何 GAD/OptTS 精修的原始 SDE 采样**上；BE 引导 GAD 仅运行在独立异步支路，将验证通过的 `one_R` 精英写入按 `(reactant_id, channel_key)` 索引的多通道精英表并通过离策略 CFM 自蒸馏回策略。
4. **防单端模式坍塌**：必须强制 `one_R` 拓扑门控（`both_R` 与 `no_R` 禁止正终端奖励）、规范通道键组内多样性衰减、多通道精英表、尺度均衡采样、解析 KL 与 T1x 中性锚点回放。
5. **非循环黑箱杂化 DFT 防投机审计**：独立杂化 DFT 审计员严禁参与预训练、RLVR 奖励、早停或超参选择；任何宣称 RLVR 有效的结论必须附带黑箱 DFT 指标、95% CI 与配对统计检验。
6. **不合并失败状态**：始终分账汇报 `clash`、`scf_fail`、`non_index1`、`index1_both_R`、`index1_no_R`、`verified_one_R`、`budget_exhausted`，所有重试与失败调用计入该阶段配额。

## 4. 5 项强制物理/数学不变量门禁

1. **$O(3)$ 等变与零质心**：随机旋转与反射 + 平移下等变误差 `< 2e-5`，质心漂移 `< 1e-5`。
2. **BE 电子守恒**：对称误差精确为 `0`，float64 零和投影漂移 `< 1e-15`。
3. **ODE–SDE 一致性**：`sample_sde` 与 `evaluate_sde_policy` 逐步对数概率差值 `< 1e-5`，$\theta=\theta_{\mathrm{ref}}$ 时解析 KL 精确为 `0`。
4. **Oracle 梯度资格**：接入 Lanczos / GAD / NVE QCT 前必须通过中心有限差分核验。
5. **无矩阵 Lanczos 谱对齐**：在解析双阱合成势上与全数值 Hessian 最低虚频误差 `< 1 cm^-1`。

# rxnrlvr Agent Guide

单端零标注量子可验证强化学习（RLVR）、物理搜索自博弈与反应动力学独立代码库。活跃里程碑与议题以 GitHub Issues/Milestones 为准，不在此硬编码。

## 1. 仓库边界、存储与预检

- **独立代码库**：禁导 `xtbflow`，禁写个人路径（`/home/jzzeng`、`/data/jzzeng`）；仅推 `origin`（`jinzhezenggroup/rxnrlvr`）。
- **执行环境**：本地做编辑与 CPU/mock 单测（默认快跑 `.venv/bin/pytest`，归档脚本回归 `.venv/bin/pytest -m archive`）；真实训练、DFT 与 QCT 在离线工作站 `n2`（4× RTX PRO 6000、192 CPU、无 HTTPS）执行。
- **存储规则**：大文件（数据、缓存、ckpt、日志）只写 `/data/lhshen/rxnrlvr/`（支持 `RXNRLVR_DATA_DIR` 覆盖，禁写 `/` 或入 git）；仓库仅留代码、测试、`manifests/*.json` 与紧凑 `docs/evidence/*.json`。
- **上机预检**：推 `n2` 前必跑 `python3 scripts/check_rxnrlvr_static.py`（纯 Python 3.10 标准库，忽略 `scripts/archive/`）。

## 2. 环境与后端踩坑红线（细则见 `docs/backends.md`）

- **`tblite` 线程**：`tblite`/多进程（`spawn`）脚本必须在导入任何数值库或非 `thread_env` 的 `rxnrlvr` 模块**之前**固定 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`（推荐调用 `rxnrlvr.thread_env.pin_single_thread_blas()`）；单进程 PySCF/GPU4PySCF DFT 审计脚本（`v3_2_blind_dft_audit.py`）默认 `4` 或沿用作业环境。
- **`tblite` 单位与 `<S²>`**：电子温度用 Hartree（`T_K * 3.1668115634556e-6`）；`<S²>` 缺失/未收敛保持 `NaN`（禁填 `0.0`）。
- **Torch-Free QC 边界**：除 `src/rxnrlvr/models/` 与 `src/rxnrlvr/rlvr/trainer.py` 外，核心模块禁顶层导入 `torch`、未防护的 `rxnrlvr.models` 或 `rxnrlvr.rlvr.trainer`（保障 `xtbflow-qc` / `rxnrlvr-gqc` 导入）。
- **`AIMNet2`**：仅闭壳层（`supports_open_shell=False`），子进程强制 `CUDA_VISIBLE_DEVICES=""`。
- **`GPU4PySCF`**（`xtbflow-qc`）：解析 Hessian 必开 `grid_response=True`；`wb97x-d` 不可用。
- **`GenerativeQC`**（`rxnrlvr-gqc`，无 `torch`）：需 `LD_LIBRARY_PATH=/group/software/cuda-12.9.1/lib64` 与 `GENERATIVEQC_CUDA_AUTO_FETCH=0`；坐标为 **Bohr**，`multiplicity = uhf + 1`。
- **`geometric_tric`**：缺失 `geometric` 时 fail-closed，禁止静默回退。

## 3. 科学红线

1. **显式电子态与单位**：所有接口显式传 `charge`、`uhf`（`multiplicity - 1`）并标明单位（`Å`、`_bohr`、`Eh`、`Eh/bohr`）；缺失态隔离，禁默认中性单重态。
2. **单端零泄漏与数据隔离**：单端推理/训练仅用反应物输入（`Z`、`r_coords_ang`、`b_r`、`charge`、`uhf`、反应物 `r_elec_cond`），禁泄产物/TS/参考势垒；划分以 `manifests/*.json` 为准；单端基准禁含产物对齐的双分子堆积（保持 `CYCLO70` 隔离）。
3. **信用分配解耦与 `one_R` 门控**：
   - 同策略梯度（Flow-GRPO / DiffusionNFT 等）仅作用于未精修原始采样；异步 GAD/OptTS 精英仅经离策略蒸馏/精英表回流。
   - 全失败组优势精确为 `0.0`；所有非 `verified_one_R` 终端奖励严格 `<= 0.0`（`both_R`/`no_R`/非有限势垒禁正奖励）。
4. **严格曲率认证、非循环盲测与 CRN 动力学**：
   - 严格一阶鞍点认证必须用完整/解析 Hessian（禁仅凭截断 Lanczos 通过；未确认曲率须显式标注）。
   - 独立黑箱 DFT 在训练/选参阶段调用为 `0`；匿名裁决 SHA-256 锁定前禁读映射密钥；多引擎须隔离缓存/账本且**零静默跨引擎或差分回退**；结论附 95% CI 与配对检验。
   - 盲测覆盖不足/缺失候选禁静默丢弃或下确定裁决（须报 `INCONCLUSIVE_UNDERCOVERED`）；前缀代表按序冻结（`prefix_freeze`），禁止后续 `K>k` 候选回溯覆盖 `K<=k` 代表。
   - CRN 严格认证须单独汇报根节点可达严格子图；不同构象的未统一局域反应物能差禁直接作物理 Eyring 分支比汇报，须附同参考态敏感性分析。
5. **分账汇报与命名**：分账记录 `clash`、`scf_fail`、`non_index1`、`index1_both_R`、`index1_no_R`、`verified_one_R`、`budget_exhausted`（含所有重试/失败配额）；阻尼端点验证统一称 **`bidirectional_endpoint_connectivity`**（禁称"完整双向 IRC"）。

## 4. 5 项物理/数学不变量

容差以单测为准（`pytest tests/test_rlvr_invariants.py tests/test_v3_saddle_and_mode.py`）：
1. **$O(3)$ 等变、零质心与 `[v-]` Eckart 统一**（质量加权 `M^(±1/2)` + 符号不变 `L_mode`）
2. **BE 电子守恒**（对称 + float64 零和投影）
3. **ODE–SDE 一致性**（逐步 log-prob 对齐，$\theta=\theta_{\mathrm{ref}}$ 解析 KL 为 `0`）
4. **Oracle 梯度资格**（接入 Lanczos / GAD / NVE QCT 前通过中心差分核验）
5. **无矩阵 Lanczos 谱对齐**（合成/低维基准与全 Hessian 最低虚频一致）

## 5. 速查地图

- 核心包：`src/rxnrlvr/`（含 `thread_env`、`io_utils`、`verifier/pool`、`crn/{schema,geometric_opt,routes}`、`rlvr/{arms,rewards,buffer,eval}`）
- 脚本与测试：`scripts/`（活跃 `v4_*`、`v3_2_blind_dft_audit.py`、`review_v4_results.py`、`check_rxnrlvr_static.py`；归档 `scripts/archive/{v2,v3}/` 含历史 `rxnrlvr_review.py`）| `tests/`
- 规范与参考：`manifests/`（冻结划分）| `docs/backends.md`（后端/环境）| `docs/evidence/README.md`（历史证据）

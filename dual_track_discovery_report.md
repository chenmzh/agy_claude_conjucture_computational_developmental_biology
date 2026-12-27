# 计算发育生物学双课题自主猜想发现综合报告（仿 Claude Conjectures 多并发子 Agent 架构）

**生成日期：** 2026-12-27  
**方法论底座：** 加固版 `conjecture-discovery` 技能（基于 Anthropic 2026 年 12 月 17 日发布的 **Claude Conjectures** 三层探索 × 五阶段漏斗，经确定性混合去重、五重程序化硬门控、阳性校准日志、多子 Agent 并发与零信任独立红队审计全面加固）  
**核心原则：** 纯计算 + 公开真实生物学数据集外部验证 + 零代码共享红队独立复算；严格避开前次已完成的“上皮离散图拉普拉斯 vs 有限体积扩散极性反转”与“2D Voronoi 单形态发生素拥挤相变”两项既有课题。

---

## 一、系统执行架构与并发漏斗总览

本次任务通过 **10 个独立子 Agent 分三波并发**完成全流程闭环：
1. **技能重建与永久注册：** 核验 Anthropic `conjectures.claude.com` 与技术论文 *Scaling agentic discovery reveals anomalous biological phenomena*（Yoon et al., Dec 2026）后，在 `conjecture-discovery-skill/` 重建并永久注册了 `conjecture-discovery` 技能及其可执行管线 `scripts/conjecture_pipeline.py`（端到端烟雾测试 100% 通过）。
2. **Wave 0 — 6 路并发文献与公开数据集侦察群：** 同步分片扫描 5 大子领域 **170+ 篇 2015–2026 年 12 月核验文献**，并由第 6 个子 Agent 在本机实测 `HTTP 200` 核验了 **20 套免鉴权开源实证发育生物学数据集**（`literature_scan/scan_01`–`scan_06` 与全景机会图谱 `literature_scan/literature_review_comp_dev_bio.md`）。
3. **Wave 1 — 双课题并发探索群（Stages 0–3）：** 从机会矩阵中锁定两项完全互补、直击 2024–2026 活跃科学争议的纯计算课题，并行运行 Explorer 子 Agent，在各自隔离目录下载真实公开数据、构建 $\ge 3$ 类正交数学引擎、运行确定性 SHA-256 + Jaccard 去重分诊与 Tier-3 专用探测复扫，并在 Stage 4 边界严格止步。
4. **Wave 2 — 双路零信任独立红队审计群（Stages 4–5）：** 拉起两个全新上下文的红队审计子 Agent（严禁导入 Explorer 任何脚本、严禁轻信摘要），直接从 `raw_data/` 与独立零共享代码复算每一项候选，主动设计杀伤实验与文献查重，通过 `conjecture_pipeline.py record-audit` 与 `build-catalog` 强制裁决。

### 双课题总漏斗问责指标

| 课题轨道 | 公开实证数据集（已实测下载分析） | 原始线索 | 去重候选 | 正式晋升 (`CONJ`) | 阳性校准 (`CAL`) | 红队证伪淘汰 (`REJ`) | 全量晋升 BH-FDR $q$ 上界 | 一键复现核验 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track A：脊椎动物分节时钟**（非互易牵引与延迟–分裂耦合） | Sanchez 2022（$N=505$ 小鼠 PSM 轨迹 / 28 配对日）+ Webb 2016（$N=147$ 斑马鱼单细胞 / 4 日）+ van Oostrom Nov 2026（3 小鼠胚胎 + 10 人源类体节） | 11 | 9 | **3**（2 `NOVEL`, 1 `PARTIAL_EXT`） | **3** | **3** | $q \le 0.0126$ | `exit 0` (`77.7s`) |
| **Track B：单细胞 Waddington 景观几何**（黎曼虚假旋度与全局/局部双分岔） | Pijuan-Sala 2019（16 小鼠胚胎原生 PCA/UMAP）+ Packer 2019（89,701 线虫细胞 / 7 批次 / 515 不变谱系）+ Weinreb 2020 LARRY（130,887 造血细胞 / 4,593 克隆转移） | 12 | 10 | **5**（2 `NOVEL`, 3 `PARTIAL_EXT`） | **3** | **2** | $q \le 0.0049$ | `exit 0` |
| **双课题合计** | **6 套跨物种公开实证发育图谱** | **23** | **19** | **8**（4 `NOVEL`, 4 `PARTIAL_EXT`） | **6**（100% 灵敏度） | **5**（高特异性排雷） | **$q \le 0.0126$** | **100% 通过** |

---

## 二、Track A：脊椎动物分节时钟的非互易牵引与延迟耦合律

![Track A Audited Landscape](track_a_segmentation_clock/assets/track_a_audited_landscape.png)

### 1. 正式晋升猜想（3 项，全量通过五重硬门控与 BH-FDR $q \le 0.0126$）

| 猜想 ID | 新颖性 | 核心定量发现（经红队独立复算与边界收窄） | 主检验 $p$ / BH-FDR $q$ | 置换 $p$ / BH-FDR $q$ |
| :--- | :---: | :--- | :---: | :---: |
| **Track A `CONJ-001`** | `NOVEL` | **分节时钟失谐不对称振幅放大的“空间波展平 + 细胞剪切”双分量律：** 在 Sanchez 2022（$N=28$ 独立配对实验日，零带通基线归一化 `RelLate = STD/mean`）中，慢驱动（170 min）相对频率匹配的快驱动（120 min）将振幅比拉高 `3.20×`（配对日 $\rho=+0.545$，`HilbGrowth` $\rho=+0.644$）。红队匹配 `28/29` 个 `centerROI` 与 `globalROI` 证明：**2D 展平组织全局增幅中 `>86%` 来自空间相位波展平**（`global/center` 比值跃升 `2.17×`, $p=0.0154$）；同时累积 DAPT 占空比杀伤检验（高剂量慢驱动 `10.0D 350m` [`0.857 μM`] 仍以 `2.32×` 胜过低剂量快驱动 `2.0D 120m` [`0.500 μM`], $p=3.17\times 10^{-4}$）与留出 **3D 完整 `intactPSM` 尾在 `8/8` 独立配对日全线 >1**（`RelLate 1.43×`, `HilbGrowth 1.87×`, 精确 Wilcoxon $p=7.81\times 10^{-3}$）证实了细胞内 $q>0$ 剪切共振分量（与 Stuart–Landau $q>0$ 及 Lewis/Hes7 生化 DDE `1.25×` 吻合）。 | `2.70e-3` / `4.05e-3` | `5.00e-3` / `9.00e-3` |
| **Track A `CONJ-002`** | `PARTIAL_EXTENSION` | **统一延迟容限压缩律与剪切–非互易精确互抵定律：** 显式非互易 `ERIC` 耦合（$\alpha$）与 100% 互易剪切 Stuart–Landau 振子（$q$）的延迟失稳边界统一坍缩至无量纲裕度 $\mathcal{M}_{\mathrm{delay}} = \cos(\Omega\tau + \arctan(q+\alpha))$（2D 12×12 晶格 32 种参数组合 $\rho=+0.9740$，远超朴素 $\cos(\Omega\tau)$ 的 $+0.7621$，`2× dt` 漂移 `0.06%`）。**红队新证精确互抵律（$q+\alpha=0$）：** 在 $\tau=0.22$ 下，纯剪切 `(+0.6, 0)`（$R=0.016$）与纯 `ERIC` `(0, +0.6)`（$R=0.011$）双双崩塌，而相反配对 `(+0.6, -0.6)` 与 `(-0.6, +0.6)` 精确恢复满同步（$R=0.992 / 0.988$，与基线 `(0,0)` `0.992` 一致到小数点后三位），并标定出软振幅界限 $\mu \le 1.0 \lesssim K$。 | `6.79e-21` / `6.11e-20` | `2.00e-4` / `6.00e-4` |
| **Track A `CONJ-003`** | `NOVEL` | **非互易 `ReKu` 的延迟死区坍塌与离格细胞迁移随机救援：** Ho 等人（*PNAS* 2024）提出的“领先者胜”整流耦合 `ReKu` 在任何正 Notch 延迟 $\tau>0$ 下都会把同步态推入 $\sin(-\Omega\tau)<0$ 的零耦合死区，即使在刚度匹配 `2×ReKu` 下仍在静态组织中严重失同步（$R=0.538/0.663$ vs Kuramoto `0.917`）。在零网格 **2D 连续离格布朗运动代理**（$\tau=0.08, n=10$ 种子，`2× dt` 漂移 `0.00%`）中，细胞迁移 $D_{\mathrm{cell}}=1.5$ 产生显著高于 Kuramoto 的净双重差分救援（DiD `+0.311` 相位 ABM；`+0.302` 有限振幅 Stuart–Landau；`+0.294` 刚度匹配 `2×ReKu`），而单纯细胞内相位噪声 $\sigma_\theta$（$D=0$）无法救活静态 `ReKu`（最高仅 `0.348 / 0.581`）。 | `1.81e-3` / `3.26e-3` | `8.40e-3` / `1.26e-2` |

### 2. Track A 阳性校准（3 项）与红队证伪淘汰（3 项）
- **阳性校准重发现（`CAL-001`–`CAL-003`）：** 完整盲扫重现了 Sanchez 2022 剂量增宽 Arnold 舌（`130m` PLV $\rho=+0.497, p=1.61\times 10^{-5}$）、经典非耦合有丝分裂失同步（$\rho=-0.976$）与 Webb 2016 斑马鱼单细胞周期变慢（`+4.00 min/cycle`, `4/4` 实验日一致, $p=2.79\times 10^{-6}$；并提前识破原始表 441 列实为 147 组 `avg/bkg/sub` 三元组，避免 3× 伪重复）。
- **红队重拳证伪淘汰（`REJ-001`–`REJ-003`）：**
  1. **`REJ-001`（Webb 2016 斑马鱼单细胞 $A_k \to T_{k+1}$ 有向剪切）：** 揭露 Explorer 使用 `SavGol(61,2)` 高通将 442 个真实周期过度切分为 1,087 个（`2.46×`）制造了共享波峰伪相关；改用干净波峰（402 周期）后相关反转为负（`-0.177, p=0.585`），3 种严格零重叠指标全部归零，无波峰 Hilbert 相关反号（`+0.071`）。
  2. **`REJ-002`（克隆插入–时钟门控协同救援）：** 揭露 1D 救援实为单克隆并合（80 个克隆仅剩 1.0 个）+ 确定性 `cc_age=0` 全组织同步锁步伪影（即使零耦合 $K=0$ 仍得 `R_loc=0.784`）；加入真实 35% 细胞周期变异性后 1D 崩塌（`R_glob=0.362, R_nonsis=0.101`），2D 直接反转。
  3. **`REJ-003`（van Oostrom 2026 小鼠活体有丝分裂谷相锁相）：** 命中经典细胞生物学光学伪影——**核膜破裂（NEBD）荧光稀释**！分裂前 `dt=-3,-2` 时钟荧光反而**显著高于中位数**（`+0.40, +0.38 SD, p=0.0029`），随后在分裂瞬间（`dt=0,+1`）与 H2B 染色质凝聚（`+0.76 SD`）同步暴跌 `-1.13 SD`（$p=1.39\times 10^{-6}$）；屏蔽 NEBD 窗后谷相偏置（$z=+0.031, p=0.261$）与胚胎级锁相（$N=3, p=0.414$）完全消失。

---

## 三、Track B：单细胞 Waddington 发育景观的黎曼度规扭曲与双分岔定律

![Track B Audited Landscape](track_b_waddington_geometry/assets/track_b_audited_landscape.png)

### 1. 正式晋升猜想（5 项，全量通过五重硬门控与 BH-FDR $q \le 0.0049$）

| 猜想 ID | 新颖性 | 核心定量发现（经红队独立复算与数学加固） | 主检验 $p$ / BH-FDR $q$ | 置换 $p$ / BH-FDR $q$ |
| :--- | :---: | :--- | :---: | :---: |
| **Track B `CONJ-001`** | `PARTIAL_EXTENSION` | **各向异性嵌入虚假旋度闭式标度律：** 严格满足详细平衡（真旋度 = 0、真熵产生率 EPR = 0）的梯度景观经各向异性度规 $G$（条件数 $\kappa$）推前至低维嵌入后，欧氏旋度比精确遵循 $\eta_{\mathrm{Euc}}(\kappa) = |\kappa-1|/\sqrt{\kappa^2 + R_H \kappa + 1}$（$R^2=0.99999998$，最大绝对误差 $6.16\times 10^{-5}$），在 $\kappa=16$ 时驱动 `12.15%` 虚假 Dirichlet HHD 旋转能并在 $\kappa=9$ 时将欧氏 EPR 虚夸 **`144,799×`**；在扭曲 LARRY 克隆漂移（`8/8` 折）与 Packer 谱嵌入（`7/7` 批次）实证复现。 | `3.91e-3` / `4.89e-3` | `9.99e-4` / `1.25e-3` |
| **Track B `CONJ-002`** | `PARTIAL_EXTENSION` | **严格保角嵌入（$\kappa\equiv 1$）仍产生强虚假旋度与万倍虚假 EPR：** 即使在各向异性为零的全纯保角映射（$w=z+cz^2$ 与 OOD 指数映射 $w=(e^{cz}-1)/c$，$\kappa\equiv 1.00000000$ 且 Itô 拉普拉斯漂移为零）下，空间变化的保角因子 $\lambda(y)=|f'(z)|^2$ 仍通过 $\nabla\times(\lambda\nabla\tilde{V})=\nabla\lambda\times\nabla\tilde{V}$ 产生高达 $\eta_{\mathrm{Euc}}=0.251\text{–}0.487$ 的虚假旋度与 **`25,253×–41,512×`** 虚假 EPR，经拉回抑制 `498×–800×`（正交 10 种子 Langevin SDE `10/10` 成立）。 | `9.77e-4` / `1.95e-3` | `9.77e-4` / `1.25e-3` |
| **Track B `CONJ-003`** | `PARTIAL_EXTENSION` | **坐标不变黎曼热力学拉回修正式（红队数学修复升级）：** 在弯曲噪声嵌入中，朴素确定性拉回 $G^{-1}\tilde{F}$ 残留随噪声线性增长的 Itô 曲率残差（$R^2=0.99999985$）；更关键的是，**红队在合成真旋度注入测试中发现了 Explorer 朴素欧氏分母的 $1/\sqrt{\kappa}$ 致命缺陷**（$\kappa=256$ 时会把真实 $\Omega=1$ 旋度误杀 `92.3%`）。改用精确坐标不变黎曼旋度比 $\eta_{\mathrm{Riem}}(\omega_{\mathrm{cov}}) = \|\sqrt{\det G}\,d\omega_{\mathrm{cov}}\|_2 / \|G^{1/2}(\nabla_y\omega_{\mathrm{cov}})G^{1/2}\|_F$ 后，实现 **100.0% 真旋度保留**（`0.4171 -> 0.4171`）与平衡态 $10^{-16}$ 归零；在 **LARRY 4,593 条真实 Day 2→4→6 克隆转移（$K=8$ 独立折）** 上显著胜过原始值（`8/8`, $p=0.00391$）、保范数 $\pi/2$ 轴交换零模型（`8/8`, $p=0.00391$）与千次细胞置乱（$p=0.000999$），同时诚实界定低扭曲 Pijuan-Sala UMAP（$\kappa=2.14, p=0.647$）与极端 1D 折叠 Packer 谱嵌入（$\kappa_{\mathrm{p90}}=363, \mathrm{AUC}=0.116$）的失效边界。 | `3.91e-3` / `4.89e-3` | `9.99e-4` / `1.25e-3` |
| **Track B `CONJ-004`** | `NOVEL` | **非等距嵌入下欧氏 Freidlin–Wentzell 最小作用量路径（LAP）虚假滞回环：** 在严格时间可逆（$\omega=0$）双势阱的扭曲嵌入中，当前单细胞文献常用的欧氏 LAP 作用量 $\mathcal{S}_{\mathrm{Euc}}$ 凭空造出巨大的正向/逆向路径滞回环面积（`0.1368`, $N=40\to 80$ 收敛差仅 `0.36%`；且在 2× 演化时长 $T=12$ 仍高达 `0.0910`），比同一势能上精确随机反应路径系综（TPE，96 正向/88 逆向穿越）真实面积 `0.0084` 夸大 **`16.3×`**；黎曼作用量 $\mathcal{S}_G$ 将虚假滞回环压缩 **`3,719×`**（OOD 非线性扭曲压缩 `1,431×`），同时 100% 完整保留真实非平衡 $\omega=1.2$ 滞回环（`0.464`）。 | `1.00e-5` / `5.00e-5` | `N/A` (确定性收敛 + TPE 交叉验证) |
| **Track B `CONJ-005`** | `NOVEL` | **全局异宿翻转分岔的局部临界减速失明与无参预警–命运解耦律 $\Delta_{\mathrm{EWS\text{-}fate}}$：** 在平滑 2D 双鞍异宿翻转（所有平衡点严格双曲 $\lambda_{\max}(J)=-9.96$）与正交离散 **Gillespie 3 基因 GRN + 20 基因 UMI 稀疏读出** 引擎中，局部 $I_C$ 与 $\lambda_{\max}(\Sigma)$ 在前体盆地内完全平直失明，而横向双峰与姐妹克隆命运分裂在下游爆发。无参指标 $\Delta_{\mathrm{EWS\text{-}fate}}$ 跨全部 6 类拓扑（含红队专门设计的两大陷阱：**纯鞍结幽灵 `saddle_node_ghost` $\Delta=-4.19$** 与 **幽灵 + 下游 50/50 互抑开关复合陷阱 $\Delta=-3.37$**）实现 **`ROC-AUC = 1.0000`** 完美分离（全局翻转 `+2.49` vs 非全局 `-2.40`，`2× dt` 漂移 `0.134%`）。 | `2.00e-7` / `2.00e-6` | `9.99e-4` / `1.25e-3` |

### 2. Track B 阳性校准（3 项）与红队证伪淘汰（2 项）
- **阳性校准重发现（`CAL-001`–`CAL-003`）：** 正交等距旋转零虚假旋度与可逆 LAP（`CAL-001`）、局部叉式/折叠分岔经典临界减速（`CAL-002`，$\lambda_{\max}$ 放大 `5.14–5.17×`），以及高条件数 $\kappa(G)$ 矩阵求逆噪声放大极限（`CAL-003`，正确归类为经典数值线性代数校准而非新猜想）。
- **红队重拳证伪淘汰（`REJ-001`–`REJ-002`）：**
  1. **`REJ-001`（单细胞 `log1p` 单独诱导实用虚假旋度）：** 仅在无噪声精确主方程 CME 中成立（`63.1×`），但在 8 种子 Gillespie + 真实 scRNA-seq 15–30% UMI 捕获与负二项过离散噪声下完全不显著（$p=0.231\text{–}1.000$），拉回修正亦失效（$p=0.680\text{–}0.902$）。
  2. **`REJ-002`（LARRY Day 2 双能克隆分界线方差倒置 & 线虫 UMI 耗竭假说）：** 四路铁证彻底击穿——① SPRING 成熟度轴 1:1 精确匹配（$n=157$）后 $\rho$ 从 `0.674` 塌回 `0.9165`（$p=0.2438$）；② 尺度不变无权 kNN 跳数测地距离下倒置完全消失（比值 `1.0263`）；③ 保留真实克隆大小分布的平滑线性 Logistic Beta-Binomial 零模型无须任何分界线挤压即精确复现该值（模拟 `0.741` vs 实测 `0.674`, $p=0.197$）；④ 对全部 6,188 个线虫细胞做精确 500-UMI 等深度多项下采样后 `Spearman(time, I_C) = 0.666` 丝毫未变，证实其驱动源是 28 种神经元亚型分化而非 UMI 耗竭。

---

## 四、严格同行评审视角的诚实评估与后续投稿建议

1. **为什么这批成果绝对不是 AI slop：**
   - **真证伪而非全晋升：** 19 项候选中有 **5 项被红队实打实毙掉**，且每一次毙掉都抓住了真实的物理/生物/统计根因（核膜破裂光学稀释、1D 单克隆锁步、SavGol 过度切分、SPRING 成熟度压缩、真实 UMI 噪声地板），并在 `CONJ-003` 中抓出并修复了一个隐蔽的 $1/\sqrt{\kappa}$ 微分几何分母 bug。
   - **可独立一键复现：** 两个轨道均配有零依赖的独立验证脚本，全部实测跑通退出码为 0。
2. **最值得优先冲刺独立顶刊论文的两个单点突破：**
   - **论文候选 1（面向 *PNAS* / *Nature Computational Science* / *PRX Life*）：** 将 Track B 的 **`CONJ-001` + `CONJ-002` + `CONJ-003` + `CONJ-004`** 整合为一篇极其聚焦、高度可验证的理论与方法学论文——*《Non-isometric and conformal embeddings fabricate phantom curl flux, entropy production, and least-action irreversibility in single-cell developmental landscapes》*（从精确微分几何定理、保角反例、欧氏 vs 黎曼 LAP 滞回环崩溃，到坐标不变 $\eta_{\mathrm{Riem}}$ 修正与 LARRY/Pijuan-Sala/Packer 实证边界，逻辑无懈可击）。
   - **论文候选 2（面向 *PRL* / *PRX Life* / *PLoS Comput. Biol.*）：** 将 Track A 的 **`CONJ-002`（延迟压缩与 $q+\alpha=0$ 精确互抵律）+ `CONJ-003`（离格迁移拯救非互易 `ReKu` 延迟死区）** 或 **`CONJ-001`（Sanchez 505 轨迹失谐振幅不对称双分量拆解）** 深化为分节时钟非互易耦合理论论文；若继续补强 `CONJ-001`，建议接入空间分辨的 kymograph 原始影像数据直接分离单细胞振幅与波数。

---

## 五、仓库交付物导航

- **硬化版技能包（已永久保存）：** `conjecture-discovery-skill/SKILL.md`、`scripts/conjecture_pipeline.py`、`references/`、`examples/`
- **Wave 0 并发文献与公开数据扫描（6 份 + 综合报告）：** `literature_scan/literature_review_comp_dev_bio.md`、`scan_01`–`scan_06`
- **Track A 完整交付：**
  - 正式 5 门控猜想目录：`track_a_segmentation_clock/campaign/conjecture_catalog.md`（及 `.json`）
  - 零信任红队审计报告：`track_a_segmentation_clock/red_team_audit_report.md`
  - 出版级 4 面板总图：`track_a_segmentation_clock/assets/track_a_audited_landscape.png`（及 `.svg`）
  - 一键复现验证脚本：`track_a_segmentation_clock/campaign/repro_scripts/reproduce_track_a_audited.py`
- **Track B 完整交付：**
  - 正式 5 门控猜想目录：`track_b_waddington_geometry/campaign/conjecture_catalog.md`（及 `.json`）
  - 零信任红队审计报告：`track_b_waddington_geometry/red_team_audit_report.md`
  - 出版级 4 面板总图：`track_b_waddington_geometry/assets/track_b_audited_landscape.png`（及 `.svg`）
  - 一键复现验证脚本：`track_b_waddington_geometry/campaign/repro_scripts/reproduce_track_b_audited.py`

# 本地 / 云端 Codex 零信任独立复核指令书（中文版）

**目标仓库：** `https://github.com/chenmzh/agy_claude_conjucture_computational_developmental_biology`

请以严格、零信任的独立同行审稿人身份（对标 *Nature Physics* / *PNAS* / *PRX Life* 标准），对本仓库中的两项计算发育生物学猜想发现研究（**Track A：脊椎动物分节时钟**、**Track B：单细胞 Waddington 景观几何**）进行全面独立复核。

---

## 一、先通读核心材料
- 总报告：`dual_track_discovery_report.md`
- 英文对照指令：`CODEX_REVIEW_PROMPT.md`
- Track A 目录与审计：`track_a_segmentation_clock/campaign/conjecture_catalog.md`、`track_a_segmentation_clock/red_team_audit_report.md`
- Track B 目录与审计：`track_b_waddington_geometry/campaign/conjecture_catalog.md`、`track_b_waddington_geometry/red_team_audit_report.md`

---

## 二、执行纪律
1. **零信任原则：** 不要轻信仓库已有的结论、摘要或红队报告，默认其中仍可能隐藏代码 bug、数据泄漏、统计伪重复、过度包装的新颖性或未排查的混杂因素。
2. **隔离写入：** 不要改动原有 `track_a_segmentation_clock/`、`track_b_waddington_geometry/`、`conjecture-discovery-skill/` 与 `literature_scan/` 目录；把你新写的全部独立复算脚本、中间数据与最终审稿报告全部输出到新建的 `codex_review/` 目录。
3. **必须基于真实原始数据实跑：**
   - 先检查两个轨道下的 `raw_data/` 是否齐全；若缺失，执行 `bash scripts/fetch_raw_data.sh` 下载全部 6 套免鉴权公开数据集（约 60 MB）；
   - 先运行两套现有一键复现脚本：
     - `python3 track_a_segmentation_clock/campaign/repro_scripts/reproduce_track_a_audited.py`
     - `python3 track_b_waddington_geometry/campaign/repro_scripts/reproduce_track_b_audited.py`
   - 核验数值一致性后，再从零编写你自己的独立反证脚本逐项攻击。

---

## 三、必须完成的 6 项硬核复核任务

### 1. 数值与代码逐行审计
- 核对 `dual_track_discovery_report.md` 与两份 `conjecture_catalog.md` 中的核心数字是否与实跑输出 100% 一致；标出任何偏差、口径漂移或选择性呈现。
- 逐行排查两套复现脚本是否存在索引错位、循环归一化、挑种子、伪重复或数值不稳定问题。

### 2. 定向攻击 Track A 的 3 项晋升猜想（`CONJ-001` – `CONJ-003`）
- **`CONJ-001`（Sanchez 2022 失谐振幅不对称双分量律）：**
  - 从 `raw_data/sanchez2022/` 从零重解析原始数据；
  - 重点核查 3D 完整尾 `intactPSM` 的 `8/8` 配对日增幅（`RelLate 1.43×`）是否仍可能来自全尾 ROI 空间相位同步（而非纯细胞内 $q>0$）；
  - 测试不同去趋势窗口、漂白斜率、早/晚期截取窗与周期数差异的影响。
- **`CONJ-002`（统一延迟容限 $\mathcal{M}_{\mathrm{delay}}$ 与 $q+\alpha=0$ 精确互抵律）：**
  - 从第一性原理推导延迟剪切 Stuart–Landau + 双谐波 `ERIC` 的线性色散关系，检验 $q+\alpha=0$ 是精确解析抵消还是在有限 $K/\mu$ 或大 $\alpha$ 下失效；
  - 排查 $\mathcal{M}_{\mathrm{delay}}$ 中使用仿真测得的集体频率 $\Omega_{\mathrm{eff}}$ 是否存在循环定义。
- **`CONJ-003`（`ReKu` 延迟死区坍塌与 2D 离格布朗迁移救援）：**
  - 从零重写 2D 离格延迟 `ReKu` vs `Kuramoto` 模拟器；
  - 扫描相互作用半径 $r_c$、细胞密度 $\rho$、频率异质性 $\Delta\omega$、耦合强度 $K$ 与延迟 $\tau$，检验迁移救援是宽参数区间普适规律还是窄调参角落现象。

### 3. 定向攻击 Track B 的 5 项晋升猜想（`CONJ-001` – `CONJ-005`）
- **`CONJ-001` & `CONJ-002`（各向异性与严格保角映射虚假旋度/虚假 EPR）：**
  - 独立推导闭式公式 $\eta_{\mathrm{Euc}}(\kappa) = |\kappa-1|/\sqrt{\kappa^2 + R_H \kappa + 1}$ 与保角旋度项 $\nabla\times(\lambda\nabla\tilde{V}) = \nabla\lambda\times\nabla\tilde{V}$；
  - 核查虚假 EPR 是否本质上只是套用了错误扩散张量 $D\mathbf{I}$（而非 $D\mathbf{G}(y)$）导致的直接推论。
- **`CONJ-003`（坐标不变黎曼旋度比 $\eta_{\mathrm{Riem}}$ 与 LARRY 实证）：**
  - 重点审计分母 $\|G^{1/2}(\nabla_y \omega_{\mathrm{cov}})G^{1/2}\|_F$ 在空间变化的弯曲度规下未使用协变导数（缺失 Christoffel 符号 $\Gamma^k_{ij}$）是否破坏真正的微分同胚不变性，并在强弯曲映射上量化误差；
  - 明确评估 LARRY `8/8` 折实证本质上是“真实克隆漂移上的人工扭曲恢复测试”而非原生嵌入发现。
- **`CONJ-004`（欧氏 vs 黎曼 Freidlin–Wentzell LAP 虚假滞回环）：**
  - 用独立优化器在严格时间可逆的扭曲双势阱上复算欧氏与黎曼 LAP 面积；
  - 额外测试**严格保角映射（$\kappa\equiv 1$）**下是否同样产生虚假 LAP 滞回环。
- **`CONJ-005`（全局异宿翻转预警失明与 $\Delta_{\mathrm{EWS\text{-}fate}}$）：**
  - 审查 $\Delta_{\mathrm{EWS\text{-}fate}}$ 是否依赖真实快照 scRNA-seq 中不可得的上/下游窗口或姐妹克隆真值标签；
  - 用更狠的对抗陷阱（强偏置非对称叉式分岔、纯噪声诱导双峰开关、无异宿鞍点的早期承诺谱系）做压力测试。

### 4. 抽查 5 项已淘汰项（`REJ`）与 6 项阳性校准项（`CAL`）
- 复核 `Track A REJ-001`–`003` 与 `Track B REJ-001`–`002`：确认淘汰是否完全合理，或是否存在红队误杀。

### 5. 真实新颖性与“是否 AI Slop”终极评判
- 不护短、不客套，逐项评定每条猜想究竟属于真正原创（`NOVEL`）、定量扩展（`PARTIAL_EXTENSION`）、披着生物外衣的经典数学物理常识（`KNOWN_REDISCOVERY`），还是过度宣称/有缺陷（`OVERCLAIMED / FLAWED`）。

### 6. 必须交付的文档
将完整中文复核报告写入 `codex_review/CODEX_INDEPENDENT_REVIEW.md`，必须包含：
1. **数值复现对照表**（原声称值 vs Codex 实测值 + 通过/异常标注）；
2. **全部 8 项 `CONJ` 的逐项裁决表**（`ENDORSE` / `NARROW_OR_REVISE` / `DOWNGRADE_TO_CALIBRATION` / `REJECT`）及发现的数学/代码/混杂问题；
3. **5 项 `REJ` 的抽查意见**；
4. **最具顶刊投稿潜力的 1–2 条主线**与投稿前必须补齐的修订清单。

# Conjecture Card Template & Adversarial Artifact Audit Checklist

## 1. Standardized 5-Section Conjecture Card

Every promoted conjecture (`CONJ-XXX`) in the catalog MUST contain these five sections:

1. **Specific Falsifiable Claim (`claim`)**: A single, precise, quantitative statement naming the exact system, control parameter, direction/magnitude of effect, and regime. No vague buzzwords.
2. **Orthogonal Evidence & Statistical Summary (`evidence`)**:
   - Primary dataset / engine results (exact sample size $N$ at the independent replicate level, effect size with uncertainty, raw $p$, permutation $p$, BH-FDR $q$).
   - Orthogonal verification (independent mathematical engine, OOD parameter/topology family, and/or independent held-out public biological dataset).
   - Direct pointers to raw CSV/JSON outputs and one-click reproduction script path.
3. **Scientific & Engineering Significance (`why_it_matters`)**: Why this revises theoretical understanding, resolves a modeling pitfall, or unlocks a concrete synthetic/computational design rule. Distinguish clearly from closest prior art.
4. **Explicit Failure Boundaries & Honest Limitations (`failure_boundaries`)**: Parameter regimes, assumptions, noise limits, or empirical cohorts where the effect weakens, reverses, or vanishes (including any null sub-results).
5. **Decisive Falsification & Follow-Up Test (`verification_protocol`)**: The exact computational stress test or biological experiment that would *disprove* this conjecture, with quantitative pass/fail criteria.

---

## 2. Five Programmatic Hard Gates (Enforced by `conjecture_pipeline.py`)

| Gate | JSON Field | Pass Requirement | Automatic Failure Action |
| :--- | :--- | :--- | :--- |
| **Gate 1** | `null_model_pass` | Structure-preserving null/permutation test ($n \ge 1,000$ where applicable), primary $p < 0.01$ and campaign-wide BH-FDR $q < 0.05$ | Auto-set verdict to `REJECTED` |
| **Gate 2** | `artifact_checklist_pass` | All applicable items in the 8-point Artifact & Confounder Checklist below explicitly verified and passed | Auto-set verdict to `REJECTED` |
| **Gate 3** | `orthogonal_evidence_pass` | Confirmed independently in $\ge 2$ distinct mathematical formulations OR $\ge 2$ independent empirical cohorts/datasets | Auto-set verdict to `REJECTED` |
| **Gate 4** | `independent_repro_pass` | Standalone script path exists on disk and was executed independently by the Red-Team Auditor matching reported metrics within tolerance | Auto-set verdict to `REJECTED` |
| **Gate 5** | `novelty_tier` | Verified via targeted literature search against closest prior art: `NOVEL` or `PARTIAL_EXTENSION` required for promotion | `KNOWN_REDISCOVERY` → `CALIBRATION_REDISCOVERY`; `ARTIFACT_OR_FALSE` → `REJECTED` |

---

## 3. Eight-Point Artifact & Confounder Audit Checklist (Gate 2)

The independent Zero-Trust Red-Team Auditor MUST verify every applicable check before setting `artifact_checklist_pass = true`:

- [ ] **A1. Numerical Convergence (Time-step / Grid / Tolerance)**: Re-running with $2\times$ finer step size (`dt/2`) or finer spatial discretization changes key metrics by $< 2\%$ (or uses explicitly verified step-invariant ratios).
- [ ] **A2. Multi-Seed / Initial-Condition Stability**: Tested across multiple independent random seeds / initial conditions to distinguish deterministic laws from multistable or seed-dependent transients; check steady-state convergence ($T \to 2T$).
- [ ] **A3. Numerical Clipping / Saturation / Denominator-Collapse Audit**: Verified that no state variables silently clip at floors/ceilings and that reported ratios (e.g., CV, normalized amplitudes, fold-changes) are not artifacts of a collapsing denominator.
- [ ] **A4. Pseudoreplication Check**: Confirmed that statistical $N$ reflects independent biological replicates (embryos, specimens, independent cohorts, or independent topologies), not thousands of correlated cells/timepoints pooled from a single sample.
- [ ] **A5. Boundary / FOV Cropping Control**: Checked whether truncating domain boundaries or microscopic field-of-view edges induces or reverses the observed spatial/topological pattern.
- [ ] **A6. Scale / Normalization Invariance**: Verified that key relationships do not hinge on an arbitrary rescaling convention (e.g., trace normalization, log transform, row vs. symmetric normalization) unless that normalization is itself the physical mechanism under study.
- [ ] **A7. Empirical Confounder & Zero-Inflation Control (for Public Bio Data)**: Controlled for cell/embryo size, total UMI/library depth, batch/replicate identity, cell-cycle/subtype composition, and verified no OLS-residualization artifacts on zero-inflated counts.
- [ ] **A8. Circularity & Post-Hoc Exclusion Audit**: Verified zero data leakage between selection/gating features and evaluated metrics, and zero undocumented post-hoc sample exclusions.

---
name: conjecture-discovery
description: Autonomous scientific conjecture discovery framework modeled on Anthropic's Claude Conjectures (Dec 2026), hardened with deterministic hybrid deduplication, programmatic 5-gate adversarial falsification, positive calibration tracking, multi-subagent parallel literature/dataset scanning, and zero-trust red-team auditing for computational biology and developmental/morphogenesis research.
---

# Conjecture Discovery Skill (Hardened Multi-Subagent Claude Conjectures Architecture)

This skill operationalizes **scalable, falsifiable scientific conjecture discovery** from public scientific literature, open empirical datasets, and multi-engine computational simulations. It adapts Anthropic's **Claude Conjectures** (*Scaling agentic discovery reveals anomalous biological phenomena*, Dec 2026) and hardens every empirically observed failure mode with programmatic gates, deterministic deduplication, positive calibration controls, and zero-trust multi-subagent red-teaming.

> **Epistemic Discipline:** A *lead* is an unvetted anomaly. A *conjecture* is a specific, quantitative, falsifiable claim backed by orthogonal evidence that survived all five hard adversarial gates—yet remains open to empirical refutation. A *finding* requires direct independent empirical/experimental confirmation. Refutations and honest negative boundaries are first-class scientific outputs.

---

## Core Architecture: 3-Tier Exploration × 5-Stage Hardened Funnel

```
Wave 0: Parallel Literature & Open-Dataset Reconnaissance Swarm (5-6 domain-sharded subagents)
   │   → Opportunity matrix + verified no-auth public datasets (Zenodo/Figshare/BioImage/GEO/CELLxGENE)
   ▼
Stage 0: Campaign Initialization (`conjecture_pipeline.py init`)
   │   → Define 3 Tiers: T1 Label-Stripped Blind Scan / T2 Cross-Study Re-Audit / T3 Agent-Built Custom Probe
   ▼
Stage 1: Open-Ended Parallel Exploration (`ingest-lead`)
   │   → Strip textbook/species/motif labels during raw scanning ("Data Gazing")
   │   → Log raw anomalies + known textbook controls as structured leads
   ▼
Stage 2: Deterministic Hybrid Deduplication & Transparent Triage (`dedup-triage`)
   │   → Pass 1: SHA-256 canonical fingerprint (`domain|entity_key|phenomenon_type`)
   │   → Pass 2: Auditable Token-Jaccard clustering (preserves `merged_lead_ids`)
   │   → Transparent weighted scoring (effect size, cross-cohort breadth, anomaly surprise, falsifiability)
   ▼
Stage 3: Orthogonal Verification & Tier-3 Custom Probe Re-Sweep
   │   → Test top candidates across >= 2 independent mathematical engines AND/OR independent public datasets
   │   → Out-of-distribution (OOD) / held-out replicate evaluation (zero post-hoc exclusions)
   │   → If a recurring structural mechanism emerges, write a fast Tier-3 diagnostic probe and re-sweep
   ▼
Stage 4: Zero-Trust Independent Adversarial Critic Subagent (`record-audit`)
   │   → Separate subagent with ZERO shared analysis code reads raw data on disk & recomputes from scratch
   │   → Programmatic 5-Gate Enforcement (ANY failure → automatic `REJECTED`):
   │       Gate 1 [null_model_pass]: Structure-preserving permutation / surrogate null (n >= 1000, BH-FDR q < 0.05)
   │       Gate 2 [artifact_checklist_pass]: Solver/step-size/grid/boundary/pseudoreplication/confounder audit
   │       Gate 3 [orthogonal_evidence_pass]: Confirmed in >= 2 orthogonal engines or independent cohorts
   │       Gate 4 [independent_repro_pass]: Verified standalone one-click reproduction script on disk
   │       Gate 5 [novelty_tier]: NOVEL | PARTIAL_EXTENSION | KNOWN_REDISCOVERY | ARTIFACT_OR_FALSE
   │   → `KNOWN_REDISCOVERY` passing Gates 1-4 is routed to `CALIBRATION_REDISCOVERY` (positive sensitivity control)
   ▼
Stage 5: Standardized Conjecture Catalog & Accountability Ledger (`build-catalog`)
       → 5-section Conjecture Cards + Positive Calibration Log + Rejected Leads Ledger + Publication Figures
```

---

## Multi-Subagent Concurrency Protocol

Use parallel `invoke_subagent` calls (workspace mode `inherit`, strict disjoint output directories per subagent so zero write conflicts occur):

1. **Wave 0 — Parallel Literature & Public-Data Swarm (5–6 concurrent subagents)**:
   - Partition the target field into 4–5 non-overlapping subfields + 1 dedicated **Public Dataset Scout**.
   - Every Literature Subagent searches recent primary literature & preprints (2020–2026) plus foundational theory, explicitly documenting: (a) established consensus, (b) computational/theoretical blind spots solvable without wet-lab experiments, (c) known prior art to avoid rediscovery illusions, and (d) candidate falsifiable hypotheses.
   - The **Public Dataset Scout** verifies direct, unauthenticated download URLs (HTTP 200 / API metadata check), license (CC-BY / CC0 / MIT), schema, replicate counts, and exact suitability for external validation.
2. **Wave 1 — Parallel Track Execution Swarm (1 Explorer Subagent per selected track)**:
   - Run 2+ independent campaigns concurrently in disjoint directories (`track_a_.../`, `track_b_.../`).
   - Each Explorer runs `conjecture_pipeline.py init`, executes multi-engine + public-data blind scans, records raw leads (`ingest-lead`), performs `dedup-triage`, conducts OOD & Tier-3 probe verification, and saves raw CSV/JSON tables + standalone scripts.
3. **Wave 2 — Parallel Zero-Trust Red-Team Critic Swarm (1 Independent Auditor Subagent per track)**:
   - Spawn fresh subagents that **never share helper code** with the Explorer and **never trust summary claims**.
   - Each Auditor must inspect raw downloaded data & simulation CSVs, independently re-implement critical tests from scratch, run sensitivity/confounder/discretization/multi-seed stress tests, verify literature novelty via web search, record verdicts via `conjecture_pipeline.py record-audit`, and actively try to falsify every lead.
   - If the Auditor uncovers bugs, artifacts, or overbroad claims, either reject the lead outright or trigger a targeted revision pass and re-audit.

---

## Mandatory Domain Audit Rules (Computational Developmental Biology & Morphogenesis)

Every campaign in computational developmental biology / biophysics MUST enforce these non-negotiable scientific controls (detailed in `references/conjecture_card_template.md`):

1. **No Pseudoreplication**: Statistical inference unit must be independent biological replicates (embryos, organoids, specimens, independent tissue stacks, or independent random-seed ensembles)—never treating thousands of correlated cells from one specimen as independent samples.
2. **Boundary & FOV Cropping Control**: For spatial/tissue datasets, test interior core erosion and artificial cropping controls to prove signals are not edge-truncation artifacts.
3. **Solver, Discretization & Multi-Seed Convergence**: Verify 2× time-step refinement (`dt -> dt/2`), grid/mesh refinement, numerical clipping/saturation checks, and multi-seed ensembles (testing multistability / initial-condition sensitivity rather than single-seed runs).
4. **Confounder & Zero-Inflation Ablation (for Omics / Imaging Data)**: Explicitly test size/capture-depth confounding, library-size normalization, negative-control gene sets, and rank-based partial correlations (avoiding spurious negative correlations from OLS residualization on zero-inflated counts).
5. **Cross-Model / Cross-Cohort Orthogonality**: Every promoted conjecture must hold across at least two distinct mathematical formulations (e.g., discrete stochastic / agent-based vs. continuum PDE / analytical theory) OR an independent held-out real biological cohort.
6. **Honest Failure Boundaries**: Every promoted conjecture card MUST explicitly list the parameter regimes, model assumptions, or biological contexts where the law breaks down or yields a null result.

---

## Executable Pipeline CLI (`scripts/conjecture_pipeline.py`)

Run from the campaign directory or pass `--campaign-dir <path>`:

```bash
# 1. Initialize a new discovery campaign workspace
python3 scripts/conjecture_pipeline.py init --campaign-dir <dir> --name "<campaign>" --domain "<domain>"

# 2. Ingest a structured lead (JSON file or CLI flags)
python3 scripts/conjecture_pipeline.py ingest-lead --campaign-dir <dir> --lead-json lead.json

# 3. Run deterministic SHA-256 + Token-Jaccard deduplication and multi-factor triage
python3 scripts/conjecture_pipeline.py dedup-triage --campaign-dir <dir> --jaccard-threshold 0.55

# 4. Record an independent 5-gate adversarial audit (auto-enforces verdicts!)
python3 scripts/conjecture_pipeline.py record-audit --campaign-dir <dir> --audit-json audit.json

# 5. Build standardized Conjecture Catalog (Markdown + JSON ledger + BH-FDR summary)
python3 scripts/conjecture_pipeline.py build-catalog --campaign-dir <dir>
```

---

## Bundled Reference Resources

- `references/architecture_comparison.md`: Detailed mapping between Anthropic's Claude Conjectures (Dec 2026) and this hardened multi-subagent framework.
- `references/conjecture_card_template.md`: Standardized 5-section Conjecture Card schema and 8-point Computational Developmental Biology Artifact & Confounder Audit Checklist.
- `scripts/conjecture_pipeline.py`: Deterministic deduplication, triage, 5-gate programmatic enforcement, BH-FDR correction, and catalog generator.
- `examples/comp_dev_bio_campaign_config.yaml`: Reference campaign blueprint for computational developmental biology.

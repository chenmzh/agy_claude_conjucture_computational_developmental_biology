# Autonomous Scientific Conjecture Discovery in Computational Developmental Biology

A hardened, multi-subagent implementation of Anthropic's **Claude Conjectures** (*Scaling agentic discovery reveals anomalous biological phenomena*, Dec 2026) applied to **Computational Developmental Biology**.

## Architecture
- **`conjecture-discovery-skill/`** — Reusable, hardened 3-tier exploration × 5-stage discovery funnel skill (`SKILL.md`, `references/`, `examples/`, and executable CLI `scripts/conjecture_pipeline.py`) featuring:
  - Deterministic hybrid deduplication (SHA-256 canonical fingerprint + auditable Token-Jaccard clustering)
  - Programmatic 5-gate adversarial enforcement (permutation nulls + BH-FDR $q < 0.05$, 8-point developmental-biology artifact checklist, orthogonal multi-engine/empirical verification, standalone one-click reproduction, literature novelty verification)
  - Separate `CALIBRATION_REDISCOVERY` positive-control log and `REJECTED` falsification ledger
  - Multi-subagent concurrency protocol (Wave 0 literature/dataset scouts → Wave 1 parallel Explorers → Wave 2 zero-trust independent Red-Team Auditors)
- **`literature_scan/`** — Wave 0 parallel 6-subagent reconnaissance across 170+ verified primary papers (2015–Dec 2026) and 20 programmatically verified (`HTTP 200`) open-licensed empirical developmental datasets, synthesized in `literature_review_comp_dev_bio.md`.
- **`track_a_segmentation_clock/`** — **Track A:** Nonreciprocal Entrainment Asymmetry, Delay–Mitosis Resonance, and Collective Precision Laws of the Vertebrate Segmentation Clock (4 orthogonal engines + real empirical validation on Sanchez 2022 [$N=505$ mouse PSM explants], Webb 2016 [$N=147$ isolated zebrafish Her1 cells across 4 days], and van Oostrom Nov 2026 [mouse embryos & human axioloids]).
- **`track_b_waddington_geometry/`** — **Track B:** Riemannian Metric-Induced Phantom Curl Flux, Covariant Thermodynamic Pullback, and Global-vs-Local Bifurcation Signatures in Single-Cell Waddington Landscapes (3 orthogonal engines + real empirical validation on Pijuan-Sala 2019 mouse gastrulation, Packer 2019 *C. elegans* invariant lineage, and Weinreb 2020 LARRY clonal hematopoiesis).

## Status
- [x] Stage 1–2: Reconstructed & smoke-tested `conjecture-discovery` skill
- [x] Wave 0: 6-subagent parallel literature & open-dataset reconnaissance (`scan_01`–`scan_06`)
- [x] Wave 1: Parallel Track A & Track B Explorer runs (Stages 0–3)
- [ ] Wave 2: Independent Zero-Trust Red-Team Audits (in progress)
- [ ] Stage 5: Final Conjecture Catalogs, visually verified multi-panel figures & synthesis reports

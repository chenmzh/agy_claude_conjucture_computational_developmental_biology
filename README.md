# Autonomous Scientific Conjecture Discovery in Computational Developmental Biology

A hardened, multi-subagent implementation of Anthropic's **Claude Conjectures** (*Scaling agentic discovery reveals anomalous biological phenomena*, Dec 2026) applied to **Computational Developmental Biology** — combining concurrent literature/dataset reconnaissance, multi-engine computational simulation, real open-licensed empirical validation across 6 developmental atlases, and zero-trust independent red-team falsification.

## Architecture & Funnel Results

| Track | Public Empirical Datasets Audited | Raw Leads | Deduped | Promoted (`CONJ`) | Calibration (`CAL`) | Falsified (`REJ`) | Max BH-FDR $q$ | One-Click Repro |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track A: Vertebrate Segmentation Clock** (`track_a_segmentation_clock/`) | Sanchez 2022 ($N=505$ mouse PSM tracks / 28 paired dates), Webb 2016 ($N=147$ isolated zebrafish Her1 cells / 4 days), van Oostrom Nov 2026 ($N=3$ mouse embryos + $N=10$ human axioloids) | 11 | 9 | **3** (2 `NOVEL`, 1 `PARTIAL_EXT`) | **3** | **3** | `0.0126` | Verified (`exit 0`, 77.7s) |
| **Track B: Single-Cell Waddington Landscapes** (`track_b_waddington_geometry/`) | Pijuan-Sala 2019 (16 mouse embryos native PCA/UMAP), Packer 2019 (89,701 *C. elegans* cells / 7 batches / 515 invariant lineages), Weinreb 2020 LARRY (130,887 cells / 4,593 clonal transitions) | 12 | 10 | **5** (2 `NOVEL`, 3 `PARTIAL_EXT`) | **3** | **2** | `0.0049` | Verified (`exit 0`) |
| **Total** | **6 Cross-Species Open Developmental Atlases** | **23** | **19** | **8** (4 `NOVEL`, 4 `PARTIAL_EXT`) | **6** | **5** | **`<= 0.0126`** | **100% Pass** |

---

## Audited Summary Figures

### Track A — Vertebrate Segmentation Clock
![Track A Audited Landscape](track_a_segmentation_clock/assets/track_a_audited_landscape.png)

### Track B — Single-Cell Waddington Landscapes
![Track B Audited Landscape](track_b_waddington_geometry/assets/track_b_audited_landscape.png)

---

## Repository Navigation

- **Comprehensive Synthesis Report (Chinese):** [`dual_track_discovery_report.md`](dual_track_discovery_report.md)
- **Hardened Discovery Skill (`conjecture-discovery`):** [`conjecture-discovery-skill/SKILL.md`](conjecture-discovery-skill/SKILL.md) & executable CLI [`conjecture-discovery-skill/scripts/conjecture_pipeline.py`](conjecture-discovery-skill/scripts/conjecture_pipeline.py)
- **Wave 0 Parallel Literature & Verified Open-Dataset Scans (170+ papers, 20 HTTP-200 datasets):**
  - Synthesis & Dual-Track Selection: [`literature_scan/literature_review_comp_dev_bio.md`](literature_scan/literature_review_comp_dev_bio.md)
  - Individual Scans: `scan_01_morphogen_scaling.md` through `scan_06_public_datasets.md`
- **Track A (`track_a_segmentation_clock/`):**
  - Audited 5-Gate Conjecture Catalog: [`track_a_segmentation_clock/campaign/conjecture_catalog.md`](track_a_segmentation_clock/campaign/conjecture_catalog.md)
  - Zero-Trust Red-Team Audit Report: [`track_a_segmentation_clock/red_team_audit_report.md`](track_a_segmentation_clock/red_team_audit_report.md)
  - One-Click Reproduction Script: [`track_a_segmentation_clock/campaign/repro_scripts/reproduce_track_a_audited.py`](track_a_segmentation_clock/campaign/repro_scripts/reproduce_track_a_audited.py)
- **Track B (`track_b_waddington_geometry/`):**
  - Audited 5-Gate Conjecture Catalog: [`track_b_waddington_geometry/campaign/conjecture_catalog.md`](track_b_waddington_geometry/campaign/conjecture_catalog.md)
  - Zero-Trust Red-Team Audit Report: [`track_b_waddington_geometry/red_team_audit_report.md`](track_b_waddington_geometry/red_team_audit_report.md)
  - One-Click Reproduction Script: [`track_b_waddington_geometry/campaign/repro_scripts/reproduce_track_b_audited.py`](track_b_waddington_geometry/campaign/repro_scripts/reproduce_track_b_audited.py)

## Reproduction & Local Codex Independent Review Quickstart

Third-party empirical archives (`*/raw_data/`) are excluded from git via `.gitignore`. To reproduce everything locally (macOS Apple Silicon / Linux) or launch your local **Codex** for an independent zero-trust cross-model audit:

```bash
git clone https://github.com/chenmzh/agy_claude_conjucture_computational_developmental_biology.git
cd agy_claude_conjucture_computational_developmental_biology
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/fetch_raw_data.sh   # downloads all 6 open datasets (~60 MB, no auth)

# Verify one-click audited reproductions
python3 track_a_segmentation_clock/campaign/repro_scripts/reproduce_track_a_audited.py
python3 track_b_waddington_geometry/campaign/repro_scripts/reproduce_track_b_audited.py
python3 scripts/generate_final_audited_figures.py

# Launch local Codex independent zero-trust review (see CODEX_REVIEW_PROMPT.md)
codex exec "Read CODEX_REVIEW_PROMPT.md in full and execute the complete zero-trust independent scientific audit. Write your independent verification scripts into codex_review/ and your final report to codex_review/CODEX_INDEPENDENT_REVIEW.md."
```

See [`CODEX_REVIEW_PROMPT.md`](CODEX_REVIEW_PROMPT.md) for the complete 6-point adversarial review protocol.


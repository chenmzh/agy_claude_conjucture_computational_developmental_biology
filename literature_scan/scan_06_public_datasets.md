# Scan 06: Programmatically Verified Open-Licensed Public Empirical Datasets in Computational Developmental Biology

**Reconnaissance Date:** 2026-12-27  
**Verification Environment:** Linux VM (`curl -sI -L` + REST API metadata queries + in-memory header/sheet/SQLite schema inspection; zero large files downloaded to disk)  
**Total Verified Datasets:** 20 datasets across 4 target families (100% HTTP `200` direct download verified inside this VM)

---

## 0. Critical VM Download & Infrastructure Notes (Programmatically Verified)

Before any downstream validation pipeline fetches data inside this VM, note these empirically tested host behaviors:

| Host / Endpoint | Status via `curl` | Notes & Required Workaround |
|---|---|---|
| `zenodo.org/api/records/<id>/files/<name>/content` | **HTTP 200** | **Use `curl` (or Python `subprocess.run(["curl", ...])`)**. Python's standard `urllib` receives Cloudflare `HTTP 403` on `zenodo.org`; `curl` succeeds reliably (`HTTP 200`). Rate-limit gently (~0.4s between API calls). |
| `cdn.elifesciences.org/articles/<id>/<file>` | **HTTP 200** | All *eLife* source-data `.xlsx`, `.csv`, and `.zip` files are **CC-BY-4.0** and download directly without authentication. |
| `raw.githubusercontent.com/<org>/<repo>/<branch>/<path>` | **HTTP 200** | Direct unauthenticated download; check repository SPDX license before reuse. |
| `ftp.ncbi.nlm.nih.gov/geo/series/.../suppl/...` | **HTTP 200** | Unauthenticated HTTPS mirror of NCBI GEO supplementary matrices & annotations. |
| `kleintools.hms.harvard.edu/paper_websites/...` | **HTTP 200** | Direct HTTPS download of LARRY clonal matrices & metadata. |
| `lobolab.umbc.edu/planform/downloads/...` | **HTTP 200** | Direct HTTP download of `planformDB_2.5.0.edb` (SQLite3 binary). |
| `datadryad.org/api/v2/files/<id>/download` | **HTTP 401** | Dryad v2 metadata API works (`HTTP 200`), **but direct file downloads now return `401 Unauthorized`**. **Verified Workaround:** Use Zenodo mirrors (Dryad automatically mirrored datasets to Zenodo, e.g., Dubuis 2013 → Zenodo `4997243`, Liu 2013 → Zenodo `4942019`, Liu 2024 → Zenodo `11274706`, Saykali 2019 → Zenodo `4994112`) or companion GitHub repos (`UPGON/worm-rules-eLife`), all verified `HTTP 200`. |
| `api.figshare.com/v2/...` | **HTTP 403** | Blocked from this VM; excluded from catalog in favor of `HTTP 200` Zenodo/eLife/GitHub/GEO sources. |

---

## 1. Master Ranked Top-8 Highest-Value Datasets (Cross-Family Gold Standard)

Ranked by **(a) empirical cleanliness & structured machine-readability**, **(b) true independent biological replicate count ($N$) avoiding pseudoreplication**, **(c) compact size (< 115 MB)**, **(d) unambiguous open license**, and **(e) direct power to test & falsify quantitative computational conjectures** across morphogenesis, clocks, landscapes, sloppy/inverse models, and regeneration:

| Rank | ID | Dataset & Primary Source | Family | License | Format & Verified Size | Independent Biological Replicates ($N$) | Direct Validation Power |
|---:|---|---|---|---|---|---|---|
| **1** | **D1.1** | **Dubuis, Samanta & Gregor (2013)** *Drosophila* 4-Gap-Gene Simultaneous Profiles (*Mol Syst Biol* `10.1038/msb.2012.72`) | 1: Morphogen / Gap | **CC0-1.0** | CSV in ZIP: **0.90 MB** (raw) + **0.29 MB** (proc) | **$N = 163$ independent embryos** (raw) / **$N = 23$** midsagittal time-corrected embryos; 4 genes simultaneously per embryo × 1,000 AP bins | Gold standard for optimal positional decoding, cross-gene covariance/noise suppression, sloppy GRN inference, & neighborhood-informed positional information |
| **2** | **D2.1** | **Sanchez et al. / Aulehla Lab (2022)** Mouse PSM Segmentation Clock Arnold Tongue Entrainment (*eLife* `10.7554/eLife.79575`) | 2: Clocks / Waves | **CC-BY-4.0** | 42 TSV `.txt` files: **~10–40 KB each** (< 1 MB total) | **$N = 507$ independent PSM explant/tail tracks** (443 2D `LuVeLu`, 56 intact tails `LuVeLu`, 8 `Axin2`) across 90–320 min driving periods & 0.5D–10D pulse strengths | Direct empirical falsification of phase-oscillator PRCs, Arnold tongue width/asymmetry, Kuramoto vs. amplitude-phase (Stuart-Landau) models, & Notch-Wnt phase coupling |
| **3** | **D1.2** | **Liu, Morrison & Gregor (2013)** *Drosophila* Bicoid Dosage Perturbation (Live Bcd-GFP + IF Gap/Eve) (*PNAS* `10.1073/pnas.1220912110`) | 1: Morphogen / Gap | **CC0-1.0** | `.mat` (scipy readable): **1.23 MB** (live) + **25.35 MB** (IF) | **29 transgenic Bcd-GFP fly lines** (live Bcd gradient + paired cephalic furrow position) + **6 Bcd-dosage lines** (Hb, Kr, Gt, Kni, Eve × 1,000 AP bins) | Gold standard for out-of-distribution morphogen dosage shift tests (French-flag vs. dynamic cross-repression scaling & boundary shift exponents) |
| **4** | **D2.3** | **Webb, Lengyel, ..., Oates (2016)** Single-Cell Isolated Zebrafish Her1-YFP Autonomous Oscillators (*eLife* `10.7554/eLife.08438`) | 2: Clocks / Waves | **CC-BY-4.0** | `.xlsx`: **1.60 MB** | **$N \approx 437$ single isolated PSM cells** across **4 independent experimental days/pools** (`122, 89, 137, 89` cells × 300 timepoints) | Tests stochastic limit-cycle vs. damped noise-driven oscillator conjectures, phase diffusion $D_\phi$, period drift, & collective precision gain over single cells |
| **5** | **D3.1** | **Colgan, Koblan, ..., Weissman (2026)** Mouse Embryonic Lineage Atlas — MELA (*Cell* 189(22):7154–7176) | 3: Lineage / Fate | **MIT** | `.h5td` / `.csv`: **92.71 MB** (`E7.5-R1`), **99.69 MB** (`E7.5-R3`), **87.34 MB** (UMAP), **109.47 MB** (spatial) | **$N = 16$ independent mouse embryos** (E7.5–E10.0, **>1.4M cells**, ~75% of divisions resolved via PEtracer + scRNA-seq + AP/DV spatial scores) | Unprecedented mammalian ground truth for Waddington bifurcation topology, clonal fate restriction timing, convergence vs. divergence, & lineage-transcriptome coupling |
| **6** | **D2.4** | **van Oostrom, ..., Simons & Sonnen (2026)** Mouse Embryo Tail & Axioloid Single-Cell Tracking (*Dev Cell* `10.1016/j.devcel.2026.10.005`) | 2: Clocks / Waves | **CC-BY-4.0** | 19 CSVs in ZIP: **5.51 MB** | **$N = 10$ independent axioloid organoids** (`N1–N3` bio-replicates) + **$N = 3$ independent mouse embryo tails** (~2,596 spots/organoid, 3 channels) | Tests cell-cycle × segmentation-clock phase-locking, proliferation-driven morphogen dilution, & somite-size scaling conjectures |
| **7** | **D3.2** | **Packer, Zhu, ..., Waterston & Murray (2019)** *C. elegans* Lineage-Resolved Embryonic scRNA-seq Atlas (*Science* `10.1126/science.aax1971`) | 3: Lineage / Fate | **CC-BY-4.0** (Zenodo) / Public Domain (GEO) | `.h5ad` (**29.07 MB** compact) + `.csv.gz` (**2.68 MB** metadata) | **89,701 cells** across **$N = 7$ independent batches**, **515 invariant lineage branches**, **37 terminal cell types**, continuous `embryo.time` | Ground-truth invariant lineage benchmark for trajectory inference, convergent fate differentiation (multiple lineages → same terminal state), & Waddington potential inference |
| **8** | **D4.1** | **Thommen, Werner, ..., Jülicher & Rink (2019)** Planarian Growth, Degrowth & Allometric Scaling (*eLife* `10.7554/eLife.38187`) | 4: Regeneration / Polarity | **CC-BY-4.0** | 15 `.xlsx`/`.zip` files: **0.03 MB** (Fig 3 rates) to **17.60 MB** (Fig 2 morphometrics) | **165 size/metabolic/growth entries** + thousands of measured planarian individuals spanning **$0.05\times 10^6$ to $6.5\times 10^6$ cells** (>2 orders of magnitude) | Direct quantitative test of allometric scaling laws (Kleiber's $3/4$ law vs. surface-to-volume), homeostatic turnover, & size-invariant pattern scaling |

*(Runner-up Honorable Mentions equally ready for immediate download: **D2.2 Rohde et al. 2024** zebrafish 3D in vivo Her1/Mesp tracking [Apache-2.0, $N=11$ embryos], **D4.2 PlanformDB** [0.71 MB SQLite, 1,716 planarian regeneration experiments across 119 papers], **D4.3 Campos et al. 2025/2026** Hydra Wnt regeneration [CC-BY-4.0, 52.12 MB], and **D1.5 Xiong et al. 2026** zebrafish neural tube single-cell Shh dynamics [CC-BY-4.0, 3.72 MB].)*

---

## 2. Detailed Verified Dataset Catalog by Target Family

### Family 1: Quantitative Morphogen Gradients & Gap-Gene Spatial Profiles

#### D1.1 — Dubuis, Samanta & Gregor (2013): Simultaneous 4-Gap-Gene Protein Profiles in *Drosophila*
- **Source Publication:** Dubuis JO, Samanta R, Gregor T (2013). *Accurate measurements of dynamics and reproducibility in small genetic networks.* **Molecular Systems Biology** 9:639. DOI: `10.1038/msb.2012.72`
- **Repository & DOI:** Zenodo Record `4997243` (official Dryad mirror of `10.5061/dryad.35h8v`)
- **License:** **CC0-1.0** (Public Domain)
- **Verified Direct Download URLs (`HTTP 200`):**
  - `https://zenodo.org/api/records/4997243/files/Dubuis_et_al_-_Raw_Profiles.zip/content` — **0.90 MB** (`ZIP` containing 4 CSVs: `Data_Hb_raw.csv`, `Data_Kr_raw.csv`, `Data_Gt_raw.csv`, `Data_Kni_raw.csv` + `README.txt`)
  - `https://zenodo.org/api/records/4997243/files/Dubuis_et_al_-_Processed_Profiles.zip/content` — **0.29 MB** (`ZIP` containing 4 time-corrected CSVs: `Data_Hb_proc.csv`, `Data_Kr_proc.csv`, `Data_Gt_proc.csv`, `Data_Kni_proc.csv`)
  - `https://zenodo.org/api/records/4997243/files/Dubuis%20et%20al.%20-%20Data_Fig_2B.txt/content` — **0.005 MB** (furrow canal invagination timing curve across 8 live embryos)
- **Schema & Biological Replicates (Directly Inspected):**
  - `Raw_Profiles`: **$N = 163$ independent fixed *Drosophila* nc14 embryos** (166 lines incl. 3 header lines), each simultaneously immunostained in 4 optical channels for **Hb, Kr, Gt, and Kni**! Columns: embryo ID, azimuthal orientation (`1` = midsagittal, `2` = coronal), furrow canal depth $\delta_{FC}$ ($\mu\text{m}$), estimated developmental age (min into nc14), and **1,000 equally spaced AP positions** (`0.1%–100%` egg length).
  - `Processed_Profiles`: **$N = 23$ midsagittal embryos** ($\delta_{FC} \in [10, 20]\,\mu\text{m}$), time-corrected dorsal profiles.
  - **Anti-pseudoreplication note:** Statistical tests must treat **embryos ($N=163$ or $N=23$)** as independent units, never the 1,000 spatially autocorrelated AP bins within an embryo.
- **Conjectures Testable:** Joint vs. single-gene Bayesian positional decoding; neighborhood-informed positional information; cross-gene fluctuation covariance & precision enhancement; sloppy/stiff eigenmode spectrum of the 4-gene gap GRN; developmental trajectory drift across nc14.

#### D1.2 — Liu, Morrison & Gregor (2013): Bicoid Dosage Perturbation Live & Immunofluorescence Atlas
- **Source Publication:** Liu F, Morrison AH, Gregor T (2013). *Dynamic interpretation of maternal inputs by the Drosophila segmentation gene network.* **PNAS** 110(17):6724–6729. DOI: `10.1073/pnas.1220912110`
- **Repository & DOI:** Zenodo Record `4942019` (official Dryad mirror of `10.5061/dryad.2j9p4`)
- **License:** **CC0-1.0** (Public Domain)
- **Verified Direct Download URLs (`HTTP 200`):**
  - `https://zenodo.org/api/records/4942019/files/Liu%20et%20al.%20-%20LiveImaging_data_structure.mat/content` — **1.23 MB** (`.mat`, MATLAB struct loadable via `scipy.io.loadmat`)
  - `https://zenodo.org/api/records/4942019/files/Liu%20et%20al.%20-%20Immunofluorescence_data_structure.mat/content` — **25.35 MB** (`.mat`)
  - `https://zenodo.org/api/records/4942019/files/README_for_Liu%20et%20al.%20-%20LiveImaging_data_structure.txt/content` — **< 0.01 MB**
  - `https://zenodo.org/api/records/4942019/files/README_for_Liu%20et%20al.%20-%20Immunofluorescence_data_structure.txt/content` — **< 0.01 MB**
- **Schema & Biological Replicates (Directly Inspected from READMEs):**
  - `LiveImaging_data_structure.mat`: **29 transgenic Bcd-GFP fly lines** spanning altered maternal Bicoid dosages; each line contains $N$ live-imaged embryos with left/right nuclear Bcd-GFP gradients at ~16 min into nc14 AND paired **cephalic furrow (CF) position** measured ~50 min later in the exact same embryo!
  - `Immunofluorescence_data_structure.mat`: **6 Bicoid-dosage fly lines** with dorsal & ventral 1,000-point AP intensity profiles for **Hb, Kr, Gt, Kni, and Eve** + furrow canal depth per embryo.
- **Conjectures Testable:** Non-French-flag scaling of boundary shifts vs. $\log(\text{Bcd dosage})$; dynamic relaxation of gap boundaries during nc14; out-of-distribution generalization of wild-type positional decoders under genetic morphogen perturbations.

#### D1.3 — Yang et al. / Liu Lab (2020): WT vs. Maternal `stau-` Mutant Bcd & Hb Dynamic Profiles
- **Source Publication:** Yang Z, Wu H, ..., Liu F (2020). *The dynamic transmission of positional information in stau- mutants during Drosophila embryogenesis.* **eLife** 9:e54276. DOI: `10.7554/eLife.54276`
- **Repository:** eLife CDN
- **License:** **CC-BY-4.0**
- **Verified Direct Download URLs (`HTTP 200`):**
  - `https://cdn.elifesciences.org/articles/54276/elife-54276-fig1-data1-v2.xlsx` — **0.98 MB** (7 sheets: `HbProfiles-stauHL54`, `HbProfiles-stauD3`, `HbProfiles-WT`, raw position & time-comparison tables)
  - `https://cdn.elifesciences.org/articles/54276/elife-54276-fig2-data1-v2.xlsx` — **0.04 MB** (3 sheets: `BcdProfiles-stau`, `BcdProfiles-WT`, `Bcd-dynamic profiles-stau`)
  - Additional figure data (`fig3-data1`, `fig4-data1`, `fig6-data2` `.xlsx` files also on `cdn.elifesciences.org/articles/54276/`).
- **Schema & Biological Replicates (Directly Inspected):**
  - `fig1-data1`: **$N \approx 25$ WT embryos**, **$N \approx 25$ `stauHL54` embryos**, **$N \approx 27$ `stauD3` embryos** × **1,000 AP grid points** (1,003 rows).
  - `fig2-data1`: **$N \approx 12$ WT** and **$N \approx 12$ `stau-`** Bcd profiles (100 AP bins) + 30 dynamic profiles.
- **Conjectures Testable:** Dynamic boundary velocity & stabilization under simultaneous anterior/posterior maternal gradient distortion; threshold-readout vs. gap-network feedback models.

#### D1.4 — Eck, Liu & Garcia (2020): Live Single-Nucleus MS2 *hb* Transcription + Bcd & Zelda Gradients
- **Source Publication:** Eck E, Liu J, Kazemian M, Garcia HG (2020). *Quantitative dissection of transcription in development yields evidence for transcription-factor-driven chromatin accessibility.* **eLife** 9:e56429. DOI: `10.7554/eLife.56429`
- **Repository & DOI:** Zenodo Record `4289017` (Dryad/Dash DOI: `10.6078/D1GX19`)
- **License:** **CC0-1.0**
- **Verified Direct Download URLs (`HTTP 200`):**
  - `https://zenodo.org/api/records/4289017/files/BcdLevelsNC13AllDatasets.mat/content` — **0.06 MB**
  - `https://zenodo.org/api/records/4289017/files/ZldLevelsNC13AllDatasets.mat/content` — **0.03 MB**
  - `https://zenodo.org/api/records/4289017/files/P2PWT_v1.mat/content` — **12.01 MB** (total record: 20.69 MB across 6 files, incl. `ECK_2020_Readme.txt`)
- **Conjectures Testable:** Thermodynamic vs. non-equilibrium (kinetic/pioneer-factor chromatin opening) transcriptional regulation models linking nuclear Bcd + Zelda concentrations to single-nucleus MS2 bursting & onset times.

#### D1.5 — Xiong, Tentner, ..., Megason (2026): Single-Cell Shh Response Dynamics & Fate in Zebrafish Neural Tube
- **Source Publication:** Xiong F, Tentner AR, Nandagopal S, Hiscock TW, Huang P, Megason SG (2026). *Heterogeneity of Sonic Hedgehog response dynamics and fate specification in single neural progenitors.* **eLife** 13:e96980. DOI: `10.7554/eLife.96980`
- **Repository:** GitHub `xionglab/NT_heterogeneity`
- **License:** **CC-BY-4.0**
- **Verified Direct Download URL (`HTTP 200`):**
  - `https://raw.githubusercontent.com/xionglab/NT_heterogeneity/main/Code_repository_NT2.zip` — **3.72 MB** (69 files: MATLAB analysis scripts + empirical single-cell live-tracked `.mat` datasets `All_Filters_shh_2.mat` [0.93 MB], `All_Filters_olig2_9.mat` [0.31 MB], `All_Filters_olig2_posterior.mat` [0.45 MB], `All_Filters_mnx1_4.mat` [0.44 MB])
- **Conjectures Testable:** Precision limits of single-cell morphogen readout (amplitude vs. duration integral of Shh signaling vs. downstream `olig2`/`mnx1` pMN and lateral floor plate fate commitment) in noisy, moving progenitor fields.

#### D1.6 — Additional Verified Morphogen & Scaling Datasets (Wing Disc, Zebrafish BMP, Cochlea BMP, *Drosophila* Nuclear)
1. **Liu et al. (2024) *Drosophila* Wing Disc Fat/Ds Scaling Gradients** (*eLife* `91572`; Zenodo `11274706` / `10.5061/dryad.0k6djhb8d`; **CC0-1.0**; 11 `.xlsx` files = **0.61 MB** total):
   - `https://zenodo.org/api/records/11274706/files/WT_Fat-GFP.xlsx/content` (**0.13 MB**, `HTTP 200`, **$N = 24$ independent WT wing discs**, raw AP [365 pts], DV [181 pts], and length-normalized AP/DV [102 pts] sheets)
   - `https://zenodo.org/api/records/11274706/files/WT_Ds-GFP.xlsx/content` (**0.11 MB**, `HTTP 200`, **$N = 18$ independent WT wing discs**)
2. **Zinski et al. / Umulis & Mullins Labs (2017) Zebrafish Single-Cell Nuclear BMP/P-Smad5 Gradients** (*eLife* `10.7554/eLife.22199`; **CC-BY-4.0**):
   - `https://cdn.elifesciences.org/articles/22199/elife-22199-supp1-v2.zip` (**115.71 MB**, `HTTP 200`) — whole-embryo single-nucleus P-Smad5 quantification across WT & *chordin* mutant blastula/gastrula stages + computational PDE model screens (source-sink vs. counter-gradient vs. shuttling).
3. **Thompson, Young, Munnamalai & Umulis (2023) Mammalian Cochlea Linear BMP Gradient & SOX2** (*Scientific Reports* `10.1038/s41598-023-34725-4`; Zenodo `7945096`; **BSD-3-Clause**):
   - `https://zenodo.org/api/records/7945096/files/cochlea-positional-information.zip/content` (**22.15 MB**, `HTTP 200`).
4. **Spirov, Golyandina & Shlemov (2026) Inter-Nuclear Fluorescence Variability in Early *Drosophila* Embryos** (Zenodo `24251258`; **CC-BY-4.0**):
   - `https://zenodo.org/api/records/24251258/files/JBCB_Zenodo_v03_2026-11-27.zip/content` (**27.97 MB**, `HTTP 200`) — nuclear coordinates & intermediate-scale fluorescence spatial patterns.

---

### Family 2: Developmental Segmentation Clocks & Oscillatory/Wave Time-Series

#### D2.1 — Sanchez et al. / Aulehla Lab (2022): Mouse PSM Segmentation Clock Arnold Tongue Entrainment Time-Series
- **Source Publication:** Sanchez PGL, Mochulska V, Mauffette Denis C, Mönke G, Tomita T, Tsuchida-Straeten N, Petersen Y, Sonnen K, François P, Aulehla A (2022). *Arnold tongue entrainment reveals dynamical principles of the embryonic segmentation clock.* **eLife** 11:e79575. DOI: `10.7554/eLife.79575`
- **Repository:** GitHub `PGLSanchez/EMBL-files`
- **License:** **CC-BY-4.0**
- **Verified Direct Download URLs (`HTTP 200`):**
  - Example file: `https://raw.githubusercontent.com/PGLSanchez/EMBL-files/master/ENTRAINMENT-timeseries/LUVELU/intactPSM/2.0D/2.0D_tail_140+30_DAPT.txt` — **0.04 MB**
  - Full directory tree (42 entrainment `.txt` files under `ENTRAINMENT-timeseries/LUVELU/{intactPSM,spreadout}/{0.5D,1.0D,2.0D,10.0D}/` and `AXIN2-GSAGS-ACHILLES/spreadout/2.0D/`): discoverable via `https://api.github.com/repos/PGLSanchez/EMBL-files/git/trees/master?recursive=1` (< 1 MB total for all 42 `.txt` files!).
- **Schema & Biological Replicates (Directly Inspected):**
  - Clean tab-separated tables (`TIME` in minutes as col 1; each subsequent column `YYYYMMDD_W##` is an **independent biological mouse PSM explant or intact embryo tail**!).
  - **Total verified independent biological tracks: $N = 507$** across 42 files: **$443$** 2D spread-out mPSM `LuVeLu` (Notch) explants, **$56$** intact mouse PSM tail `LuVeLu` tracks, and **$8$** `Axin2-GSAGS-Achilles` (Wnt) explants across driving periods `90+30` to `320+30` min and DAPT pulse strengths (`0.5D`, `1.0D`, `2.0D`, `10.0D` vs. DMSO `CTRL`).
- **Conjectures Testable:** Phase-response curve (PRC) inference; Arnold tongue geometry ($1:1$, $2:1$ entrainment boundaries); phase-locking time vs. detuning; radial relaxation (isochron curvature / amplitude-phase coupling) vs. pure Kuramoto phase models; Notch-Wnt phase-shift modulation.

#### D2.2 — Rohde, Bercowsky-Rama, Negrete, ..., Jülicher & Oates (2024): Zebrafish Segmentation Clock In Vivo 3D Tracking & In Vitro Single-Cell Her1/Mesp Dynamics
- **Source Publication:** Rohde LA, Bercowsky-Rama A, Negrete J, Valentin G, Naganathan SR, Desai RA, Strnad P, Soroldoni D, Jülicher F, Oates AC (2024). *Cell-autonomous timing drives the vertebrate segmentation clock's wave pattern.* **eLife** 12:RP93764 / e93764. DOI: `10.7554/eLife.93764`
- **Repository:** GitHub `EPFL-TOP/WSC_NotebooksPaper` (239 files in `Data/`: 59 `.csv`, 63 `.xlsx`, 23 `.npy`, plus analysis notebooks)
- **License:** **Apache-2.0**
- **Verified Direct Download URLs (`HTTP 200`):**
  - `https://raw.githubusercontent.com/EPFL-TOP/WSC_NotebooksPaper/main/Data/In_vivo_data/Position2_TB_to_TB_PSM_SOM-vertices.csv` — **2.75 MB** (3D in vivo tracked PSM/tailbud/somite cells & intensities)
  - `https://raw.githubusercontent.com/EPFL-TOP/WSC_NotebooksPaper/main/Data/Figure%201/Figure%201F-I/Her%201%20Data/Position2-somite-vertices.csv` — **3.61 MB** (and corresponding `-edges.csv` lineage/track link tables)
  - `https://raw.githubusercontent.com/EPFL-TOP/WSC_NotebooksPaper/main/Data/FGF/wsc433_mean_intensities_2022.xlsx` — **0.08 MB** (in vitro FGF perturbation single-cell intensity tracks; plus `wsc436`, `wsc443`, `wsc444` and `Figure S3/TB/Peak_Time_TB_checked.xlsx`, `Maxima_Intensity_TB_checked.xlsx`, `Mesp_Intensity_TB_checked.xlsx`)
- **Biological Replicates:** **$N = 11$ zebrafish embryos** (in vivo 3D tracking; $n = 174$ tracked single cells, $421$ successive cycle period ratios) + multi-condition isolated tailbud/PSM cell cultures ± FGF8b.
- **Conjectures Testable:** Cell-autonomous frequency slowing (intrinsic timer) vs. spatial FGF gradient control of kinematic phase waves; Doppler effect in shrinking PSM; transition from Her1 oscillations to Mesp somite arrest.

#### D2.3 — Webb, Lengyel, ..., Morelli & Oates (2016): Isolated Single-Cell Zebrafish Her1-YFP Autonomous Oscillator Time-Series
- **Source Publication:** Webb AB, Lengyel IM, Jörg DJ, Valentin G, Jülicher F, Morelli LG, Oates AC (2016). *Persistence, period and precision of autonomous cellular oscillators from the zebrafish segmentation clock.* **eLife** 5:e08438. DOI: `10.7554/eLife.08438`
- **Repository:** eLife CDN
- **License:** **CC-BY-4.0**
- **Verified Direct Download URL (`HTTP 200`):**
  - `https://cdn.elifesciences.org/articles/08438/elife-08438-fig1-data3-v2.xlsx` — **1.60 MB** (4 sheets corresponding to 4 independent experimental dates/embryo dissociations: `280711` [122 cells], `070312` [89 cells], `250112` [137 cells], `251012` [89 cells] × **300 timepoints** each!)
- **Biological Replicates (Directly Inspected):** **$N \approx 437$ isolated single zebrafish PSM cells** across **4 independent experimental days** (hierarchical replicate structure: days/pools → individual cells → timepoints).
- **Conjectures Testable:** Self-sustained noisy limit cycle vs. noise-induced oscillations (Stuart-Landau Hopf bifurcation test); colored vs. white phase/frequency noise autocorrelation; single-cell vs. coupled-tissue period and precision scaling.

#### D2.4 — van Oostrom, Li, ..., Simons & Sonnen (2026): Mouse Embryo Tail & Axioloid Single-Cell Tracking (Cell Proliferation × Segmentation Clock)
- **Source Publication:** van Oostrom MJ, Li YI, ..., Simons BD, Sonnen KF (2026). *Coupling of cell proliferation to the segmentation clock promotes robust somite scaling.* **Developmental Cell** 61(11). DOI: `10.1016/j.devcel.2026.10.005`
- **Repository & DOI:** Zenodo Record `23717093` (`10.5281/zenodo.23717093`)
- **License:** **CC-BY-4.0**
- **Verified Direct Download URL (`HTTP 200`):**
  - `https://zenodo.org/api/records/23717093/files/vOostrom_Single-cell-Tracking_raw-files.zip/content` — **5.51 MB** (`ZIP` containing **19 clean `.csv` files**)
- **Schema & Biological Replicates (Directly Inspected):**
  - **10 independent axioloid organoids** across 3 biological replicates (`AxioloidTracksN1A1..N1A4`, `N2A1..N2A3`, `N3A1..N3A3.csv`, ~2,596 tracked spots/file with multi-channel Ch1/Ch2/Ch3 mean/std/median fluorescence + frame + track IDs) + **6 mouse embryo tail tracking CSVs** (`Embryo 1–3` for Fig 1I–L and Fig 2B–C, up to 3.4 MB each).
- **Conjectures Testable:** Phase-locking between cell-cycle progression ($T_{cc} \approx 13.5\,\text{h}$) and segmentation clock ($T_{clk} \approx 2.7\,\text{h}$, $5:1$ harmonic ratio); proliferation-coupled morphogen dilution & somite scaling invariance.

#### D2.5 — Uriu, Liao, Oates & Morelli (2021): Zebrafish Segmentation Clock Desynchronization & Pattern Recovery
- **Source Publication:** Uriu K, Liao BK, Oates AC, Morelli LG (2021). *From local resynchronization to global pattern recovery in the zebrafish segmentation clock.* **eLife** 10:e61358. DOI: `10.7554/eLife.61358`
- **Repository:** eLife CDN
- **License:** **CC-BY-4.0**
- **Verified Direct Download URL (`HTTP 200`):**
  - `https://cdn.elifesciences.org/articles/61358/elife-61358-fig1-data1-v2.xlsx` — **0.05 MB** (5 sheets: `tw=0ss`, `tw=3ss`, `tw=6ss`, `tw=9ss`, `tw=12ss`, ~34 embryos/somite defect rows per washout timepoint) + `https://cdn.elifesciences.org/articles/61358/elife-61358-code1-v2.zip`.
- **Conjectures Testable:** Critical coupling threshold & topological defect annihilation times during local-to-global Kuramoto resynchronization after Notch inhibition (DAPT) washout.

---

### Family 3: Cell Fate Landscapes, Lineage Tracing & Embryonic Development Atlases

#### D3.1 — Colgan, Koblan, ..., Smith & Weissman (2026): Mouse Embryonic Lineage Atlas (MELA)
- **Source Publication:** Colgan WN, Koblan LW, Villagrana J, ..., Yosef N, Smith ZD, Weissman JS (2026). *Comprehensive lineage tracing maps the landscape of cell fate decisions in mouse embryogenesis.* **Cell** 189(22):7154–7176.e20.
- **Repository & DOI:** Zenodo Record `23088914` (`10.5281/zenodo.23088914`; web portal `https://mela.wi.mit.edu/`)
- **License:** **MIT License**
- **Verified Direct Download URLs (`HTTP 200`, compact files < 115 MB):**
  - `https://zenodo.org/api/records/23088914/files/E7.5-R1.h5td/content` — **92.71 MB** (HDF5 TreeData: full scRNA-seq counts + cell metadata + PEtracer lineage tree for embryo `E7.5-R1`)
  - `https://zenodo.org/api/records/23088914/files/E7.5-R3.h5td/content` — **99.69 MB** (embryo `E7.5-R3`; `E7.5-R2.h5td` is 111.02 MB)
  - `https://zenodo.org/api/records/23088914/files/E7.5-E10_umap.csv/content` — **87.34 MB** (UMAP1, UMAP2 across all 1.4M+ cells)
  - `https://zenodo.org/api/records/23088914/files/E7.5-E10_spatial_scores.csv/content` — **109.47 MB** (per-cell `ap_score`, `dv_score`, `neural_ap_score`)
- **Biological Replicates:** **$N = 16$ independent mouse embryos** staged at half-day intervals (`E7.5` × 3, `E8.0` × 3, `E8.5` × 3, `E9.0` × 3, `E9.5` × 3, `E10.0` × 1), >1.4 million cells, resolving ~75% of all embryonic cell divisions.
- **Conjectures Testable:** Waddington landscape catastrophe topology (binary choice vs. flip bifurcations); lineage restriction vs. transcriptional commitment lag; ancestral linkage matrices; cross-embryo reproducibility of fate proportions and AP/DV spatial gene programs.

#### D3.2 — Packer, Zhu, ..., Trapnell, Kim, Waterston & Murray (2019): *C. elegans* Lineage-Resolved Embryonic scRNA-seq Atlas
- **Source Publication:** Packer JS, Zhu Q, Huynh C, Sivaramakrishnan P, Preston E, Dueck H, Stefanik D, Tan K, Trapnell C, Kim J, Waterston RH, Murray JI (2019). *A lineage-resolved molecular atlas of C. elegans embryogenesis at single-cell resolution.* **Science** 365(6459):eaax1971. DOI: `10.1126/science.aax1971`
- **Repositories:** Zenodo Record `7496490` (`10.5281/zenodo.7496490`) & NCBI GEO `GSE126954`
- **License:** **CC-BY-4.0** (Zenodo `7496490`) / **Public Domain** (NCBI GEO)
- **Verified Direct Download URLs (`HTTP 200`):**
  - `https://zenodo.org/api/records/7496490/files/packer19_small.h5ad/content` — **29.07 MB** (compact AnnData `.h5ad` object!)
  - `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE126nnn/GSE126954/suppl/GSE126954_cell_annotation.csv.gz` — **2.68 MB** (complete 89,701-cell annotation table)
  - `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE126nnn/GSE126954/suppl/GSE126954_gene_by_cell_count_matrix.txt.gz` — **249.17 MB** (full UMI matrix; slightly >200 MB, use `packer19_small.h5ad` for fast testing!)
- **Schema & Biological Replicates (Directly Inspected):**
  - **89,701 single cells** across **$N = 7$ independent collection batches** (`Murray_b01`, `Murray_b02`, `Murray_r17`, `Waterston_300/400/500_minutes`), mapped to **515 unique invariant lineage branches** (`AB`, `MS`, `E`, `C`, `D`, `P4` trees) and **37 terminal cell types**, with continuous `embryo.time` (min).
- **Conjectures Testable:** Lineage-transcriptome correlation breakdown prior to terminal differentiation; convergent differentiation (disparate lineage branches converging to identical terminal attractors); ground-truth benchmark for pseudotime/OT/Waddington landscape reconstruction.

#### D3.3 — Jankele, Jelier & Gönczy (2021): *C. elegans* 4D Nuclear Lineage Tracking Under Zygotic Cleavage Equalization
- **Source Publication:** Jankele R, Jelier R, Gönczy P (2021). *Physically asymmetric division of the C. elegans zygote ensures invariably successful embryogenesis.* **eLife** 10:e61714. DOI: `10.7554/eLife.61714`
- **Repository:** GitHub `UPGON/worm-rules-eLife` (companion to Dryad `10.5061/dryad.ghx3ffbmx`, CC0-1.0)
- **License:** **GPL-3.0** (GitHub repo; underlying data **CC0-1.0** on Dryad)
- **Verified Direct Download URLs (`HTTP 200`):**
  - `https://raw.githubusercontent.com/UPGON/worm-rules-eLife/worm-rules/200723_embryos.RData` — **3.20 MB**
  - `https://raw.githubusercontent.com/UPGON/worm-rules-eLife/worm-rules/191031_Segmented_lineages.RData` — **1.85 MB**
  - `https://raw.githubusercontent.com/UPGON/worm-rules-eLife/worm-rules/200723_all_lineaged_embryos.xlsx` — **0.02 MB** (**$N = 90$ independent lineaged embryos**)
  - `https://raw.githubusercontent.com/UPGON/worm-rules-eLife/worm-rules/R_scripts/CellFates.csv` — **0.08 MB**
- **Biological Replicates (Directly Inspected):** **$N = 90$ independent 4D-tracked *C. elegans* embryos** (WT + physically equalized `AB = P1` via LIN-5 inactivation/optogenetics, traced via StarryNite/WormDeLux to canonical Sulston names).
- **Conjectures Testable:** Cell-size asymmetry thresholds for viability & cell-cycle scaling; robustness of 3D cell packing & contact-mediated signaling (Notch/Wnt) under geometric perturbation.

#### D3.4 — Saykali et al. (2019) 4D Mouse Gastrulation Tracking & Pijuan-Sala et al. (2019) Gastrulation Erythroid Trajectory
1. **Saykali et al. (2019)** (*eLife* `10.7554/eLife.42434`; Zenodo `4994112` / Dryad `10.5061/dryad.8g1nn0j`; **CC0-1.0**):
   - `https://zenodo.org/api/records/4994112/files/Zip1.zip/content` — **5.57 MB** (`HTTP 200`): 4D live single-cell migration trajectories of embryonic vs. extra-embryonic mesoderm during mouse gastrulation EMT.
2. **Pijuan-Sala et al. (2019) Downsampled Gastrulation Erythroid Lineage** (*Nature* `10.1038/s41586-019-0933-9`; Zenodo `15462498`; **CC-BY-4.0**):
   - `https://zenodo.org/api/records/15462498/files/adata.h5ad/content` — **17.50 MB** (`HTTP 200`): Ready-to-run AnnData object with spliced/unspliced counts for RNA velocity, dynamical potential, & fate-bifurcation benchmarking.

#### D3.5 — Weinreb, Rodriguez-Fraticelli, Camargo & Klein (2020): LARRY Clonal Lineage Tracing (Compact Clonal + Manifold Subset)
- **Source Publication:** Weinreb C, Rodriguez-Fraticelli A, Camargo FD, Klein AM (2020). *Lineage tracing on transcriptional landscapes links state to fate during differentiation.* **Science** 367(6479):eaaw3381. DOI: `10.1126/science.aaw3381`
- **Repository:** Harvard Klein Lab `kleintools.hms.harvard.edu` (linked from `AllonKleinLab/paper-data`; GEO `GSE140802`)
- **License Note:** Publicly released academic dataset accompanying *Science* & NCBI GEO `GSE140802`; **caveat:** no formal SPDX `LICENSE` file in `AllonKleinLab/paper-data`.
- **Verified Direct Download URLs (`HTTP 200`, compact subset = 2.36 MB total):**
  - `https://kleintools.hms.harvard.edu/paper_websites/state_fate2020/stateFate_inVitro_metadata.txt.gz` — **2.11 MB** (**130,887 cells** with `Time point` [days 2, 4, 6], `Starting population` [LSK vs. LK], `Cell type annotation`, `Well` replicate, `SPRING-x`, `SPRING-y`)
  - `https://kleintools.hms.harvard.edu/paper_websites/state_fate2020/stateFate_inVitro_clone_matrix.mtx.gz` — **0.19 MB** (sparse cell × lentiviral clone barcode matrix)
  - `https://kleintools.hms.harvard.edu/paper_websites/state_fate2020/stateFate_inVitro_gene_names.txt.gz` — **0.06 MB**
  - *(Note: full normalized gene count matrix `stateFate_inVitro_normed_counts.mtx.gz` is 1,969.87 MB — avoid unless specifically needed; the 2.36 MB metadata + clone matrix already supports full clonal fate coupling, Markov vs. non-Markov memory, and optimal-transport transition validation!)*

---

### Family 4: Regeneration & Axial Polarity Quantitative Datasets

#### D4.1 — Thommen, Werner, ..., Friedrich, Jülicher & Rink (2019): Planarian Allometric Scaling, Growth & Degrowth
- **Source Publication:** Thommen A, Werner S, Frank O, Philipp J, Knittelfelder O, Quek Y, Fahmy K, Shevchenko A, Friedrich BM, Jülicher F, Rink JC (2019). *Body size-dependent energy storage causes Kleiber's law scaling of the metabolic rate in planarians.* **eLife** 8:e38187. DOI: `10.7554/eLife.38187`
- **Repository:** eLife CDN (15 `.xlsx`/`.zip` source data files)
- **License:** **CC-BY-4.0**
- **Verified Direct Download URLs (`HTTP 200`):**
  - `https://cdn.elifesciences.org/articles/38187/elife-38187-fig3-data1-v1.xlsx` — **0.03 MB** (5 sheets: `C-DegrowthRates`, `C-GrowthRates`, `D-MetabolicRatePerCell`, `E-EnergyInfluxPerCell`, `F-EnergyContentPerCell`; 165 rows)
  - `https://cdn.elifesciences.org/articles/38187/elife-38187-fig2-data2-v1.xlsx` — **17.60 MB** (large-scale individual planarian size/morphometric scaling dataset)
  - `https://cdn.elifesciences.org/articles/38187/elife-38187-fig1-data1-v1.xlsx` — **0.04 MB** & `fig2-data1-v1.xlsx` — **0.02 MB** (`1–2 weeks-starved` vs. `3 weeks-starved` cohorts, 53 rows)
- **Biological Replicates:** Hundreds of independent *Schmidtea mediterranea* individuals spanning **>2 orders of magnitude in cell number ($0.05 \times 10^6$ to $6.5 \times 10^6$ cells)** across fed-growth and starved-degrowth regimes.
- **Conjectures Testable:** Kleiber's $3/4$ allometric scaling law; cell-number vs. body-mass/area/energy-store scaling laws; growth-degrowth symmetry & dynamical size homeostasis in whole-body regenerators.

#### D4.2 — PlanformDB (Lobo, Malone & Levin 2013): Formalized Graph-Encoded Planarian Regeneration Phenotype Database
- **Source Publication:** Lobo D, Malone TJ, Levin M (2013). *Planform: an application and database of graph-encoded planarian regenerative experiments.* **Bioinformatics** 29(8):1098–1100. DOI: `10.1093/bioinformatics/btt088` (see also *Biology Open* 2(2):156–169, `10.1242/bio.20133400`)
- **Repository:** UMBC Lobo Lab
- **License Note:** SQLite3 database freely available for academic/research download (described as freely available / SQLite public domain in *Bioinformatics* 2013; **caveat:** no formal SPDX license file embedded inside the `.edb` binary).
- **Verified Direct Download URL (`HTTP 200`):**
  - `http://lobolab.umbc.edu/planform/downloads/planformDB_2.5.0.edb` — **0.71 MB** (native **SQLite3** file readable directly via Python `sqlite3.connect(...)`!)
- **Schema & Independent Experimental Records (Directly Inspected via `sqlite3`):**
  - **`Experiment` = 1,716 formalized regeneration experiments** curated from **`Publication` = 119 peer-reviewed papers** across **`Species` = 17 planarian species**!
  - Perturbation richness: **`RNAi` = 412 unique genes** (`1,207` `ExperimentRNAi` links), **`Drug` = 37 compounds** (`316` `ExperimentDrug` links), **`Manipulation` = 284 surgical geometries** (`256` crops, `163` removals, `88` grafts/joins, `31` irradiations), yielding **`ResultantMorphology` = 3,114 graph-encoded axial/organ outcomes** (`2,630` organs, `1,181` body regions, `811` region links).
- **Conjectures Testable:** Systematic falsification of reaction-diffusion, NCA, bioelectric, and Wnt/Notum axial polarity models against 1,716 real surgical + genetic + pharmacological perturbation outcomes (e.g., predicting double-head, double-tail, graft-induced ectopic axis, and size/position polarity failure modes).

#### D4.3 — Campos et al. / Juliano Lab (2025/2026): Wnt Signaling & Evolutionary Loss/Rescue of *Hydra* Foot Regeneration
- **Source Publication:** Campos et al. / Juliano CE Lab (2025/2026). *Wnt signaling restores evolutionary loss of regenerative potential in Hydra.* **Nature Communications**. DOI: `10.1038/s41467-025-66299-2`
- **Repository & DOI:** Zenodo Record `17476371` (`10.5281/zenodo.17476371`; companion to Dryad `10.5061/dryad.70rxwdc8k`)
- **License:** **CC-BY-4.0**
- **Verified Direct Download URL (`HTTP 200`):**
  - `https://zenodo.org/api/records/17476371/files/cejuliano/oligactis_foot_regeneration-v.1.zip/content` — **52.12 MB** (`ZIP` containing comparative *H. oligactis* vs. *H. vulgaris* RNA-seq CPM matrices `mat.ALP.OLI.csv`, experimental design table `design.ALP.OLI.csv`, and differential expression time-course CSVs under Wnt activation [alsterpaullone] vs. DMSO control).
- **Conjectures Testable:** Bifurcation / threshold models of Wnt-dependent axial organizer reactivation and cross-species loss/rescue of regenerative capacity.

#### D4.4 — Cazet, Cho & Juliano (2021) Injury-Induced Ectopic Wnt Organizers & Macias-Muñoz (2025) *Hydra* Regeneration TPM Time-Course
1. **Cazet, Cho & Juliano (2021)** (*eLife* 10:e60562, `10.7554/eLife.60562`; **CC-BY-4.0**):
   - **9 open `.xlsx` source data files** on eLife CDN (`HTTP 200`), e.g., `https://cdn.elifesciences.org/articles/60562/elife-60562-fig1-data1-v2.xlsx` (**1.44 MB**, 8 sheets) + `fig2-data1`, `fig3-data1`, `supp1` — quantifies generic injury-induced Wnt/organizer dynamics and iCRT14 Wnt-inhibition perturbations during *Hydra* head/foot regeneration.
2. **Macias-Muñoz (2025)** (Zenodo Record `15643981`, `10.5281/zenodo.15643981`; **CC-BY-4.0**):
   - `https://zenodo.org/api/records/15643981/files/Hydra_Regeneration_tpm_matrix.txt/content` — **2.30 MB** (`HTTP 200`), clean TSV of **28,046 genes × 14 samples** (7 regeneration timepoints: `0, 2, 4, 6, 12, 24, 48 hr` × **$N = 2$ biological replicates** each).

#### D4.5 — Sinigaglia et al. (2020) Regenerating Jellyfish (*Clytia*) Pattern Regulation & Scimone et al. (2016) Planarian AP FGFRL-Wnt Muscle scRNA-seq
1. **Sinigaglia, Peron, ..., Leclère (2020)** (*eLife* 9:e54868, `10.7554/eLife.54868`; **CC-BY-4.0**):
   - **8 open `.xlsx` source data files** (`HTTP 200`), e.g., `https://cdn.elifesciences.org/articles/54868/elife-54868-fig2-data1-v2.xlsx` (**0.02 MB**, **$N = 184$ regenerating *Clytia* umbrella fragments**), plus `fig3-data1`, `fig4-data1`, `fig10-data1`, `fig10-data2` — quantitative morphometrics of wound closure, radial symmetry restoration, and Wnt-dependent axial polarity reformation.
2. **Scimone, Cote, Rogers & Reddien (2016)** (*eLife* 5:e12845, `10.7554/eLife.12845`; **CC-BY-4.0**):
   - `https://cdn.elifesciences.org/articles/12845/elife-12845-supp1-v2.xlsx` (**0.15 MB**, `HTTP 200`, 8 sheets) — single-cell RNA-seq of **$N = 115$ planarian muscle cells** (`n = 23, 38, 35, 22` across distinct AP body regions in 2 experiments) defining 44 regionally expressed Wnt/FGFRL positional control genes (PCGs).

---

## 3. Quick Cross-Reference: Matching Verified Datasets to Conjecture Domains (`scan_01`–`scan_05`)

| Conjecture Domain (Sibling Scans) | Recommended Primary Datasets (Verified `HTTP 200`) | Key Empirical Observable(s) |
|---|---|---|
| **Morphogen Scaling & Positional Information (`scan_01`)** | **D1.1** (Dubuis 2013), **D1.2** (Liu 2013), **D1.3** (Yang 2020), **D1.6** (Liu 2024 Wing Disc, Zinski 2017 Zebrafish BMP, Thompson 2023 Cochlea BMP) | Simultaneous 4-gene covariance ($N=163$ embryos), 29 Bcd dosage lines + CF shift, WT vs. `stau-` dynamic boundary shifts, raw vs. normalized wing disc scaling ($N=24, 18$ discs) |
| **Waddington Landscapes & Cell Fate Decisions (`scan_02`)** | **D3.1** (MELA 2026), **D3.2** (Packer 2019 *C. elegans*), **D3.3** (Jankele 2021 4D), **D3.5** (Weinreb 2020 LARRY), **D1.5** (Xiong 2026 Shh neural tube) | Reconstructed PEtracer lineage trees + scRNA-seq ($N=16$ mouse embryos), 515 invariant worm lineages (89.7k cells), 130.9k LARRY clonal fates, single-cell Shh→pMN fate trajectories |
| **Segmentation Clocks & Developmental Waves (`scan_03`)** | **D2.1** (Sanchez 2022 Arnold tongue), **D2.2** (Rohde 2024 zebrafish 3D), **D2.3** (Webb 2016 single-cell Her1), **D2.4** (van Oostrom 2026 clock×cell cycle), **D2.5** (Uriu 2021 resync) | 507 mouse PSM entrainment tracks across driving periods/amplitudes, ~437 isolated zebrafish oscillators, 10 axioloids + 3 mouse tails, 11 zebrafish 3D embryos |
| **Inverse Problems, Identifiability & Sloppy Models (`scan_04`)** | **D1.1** (Dubuis 2013), **D1.2** (Liu 2013), **D1.4** (Eck 2020 MS2), **D2.1** (Sanchez 2022), **D2.3** (Webb 2016) | Rich multi-perturbation / multi-timepoint datasets permitting out-of-distribution cross-validation (train WT → test 6 Bcd dosage lines or test across Arnold tongue detunings) |
| **Regeneration, Axial Polarity & NCA (`scan_05`)** | **D4.1** (Thommen 2019 planarian scaling), **D4.2** (PlanformDB 1,716 experiments), **D4.3** (Campos 2025/2026 *Hydra* Wnt), **D4.4** (Cazet 2021 / Macias-Muñoz 2025), **D4.5** (Sinigaglia 2020 *Clytia* / Scimone 2016 PCGs) | 1,716 graph-encoded surgical+RNAi+drug regeneration outcomes, >2-order-of-magnitude body-size scaling, comparative Wnt rescue RNA-seq time-courses, 184 regenerating *Clytia* fragments |

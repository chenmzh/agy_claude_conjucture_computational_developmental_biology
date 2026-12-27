#!/usr/bin/env bash
# Fetch all 6 verified open-licensed (CC0 / CC-BY-4.0 / MIT) empirical developmental
# datasets into the exact raw_data/ layout expected by Track A & Track B scripts.
# Portable across macOS (Apple Silicon / Intel) and Linux. Uses curl (avoids Zenodo
# Cloudflare 403 on Python urllib). Safe to re-run (skips existing non-empty files).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TA_RAW="${ROOT_DIR}/track_a_segmentation_clock/raw_data"
TB_RAW="${ROOT_DIR}/track_b_waddington_geometry/raw_data"

mkdir -p "${TA_RAW}/sanchez2022" "${TA_RAW}/vanoostrom2026" "${TB_RAW}"

fetch_file() {
  local url="$1"
  local dest="$2"
  local label="$3"
  if [[ -s "${dest}" ]]; then
    echo "[SKIP] ${label} already exists ($(du -h "${dest}" | cut -f1))"
    return 0
  fi
  echo "[GET]  ${label} -> ${dest}"
  mkdir -p "$(dirname "${dest}")"
  curl -fL --retry 3 --retry-delay 2 -sS "${url}" -o "${dest}.part"
  mv "${dest}.part" "${dest}"
  echo "[OK]   ${label} ($(du -h "${dest}" | cut -f1))"
}

echo "=== Track A Empirical Datasets (~8 MB compressed) ==="

# 1. D2.1 Sanchez et al. (2022, eLife) — 42 mouse PSM entrainment TSV files (CC-BY-4.0)
TREE_JSON="${TA_RAW}/sanchez2022_tree.json"
if [[ ! -s "${TREE_JSON}" ]]; then
  echo "[GET]  Sanchez 2022 GitHub file manifest"
  curl -fL --retry 3 -sS "https://api.github.com/repos/PGLSanchez/EMBL-files/git/trees/master?recursive=1" -o "${TREE_JSON}.part"
  mv "${TREE_JSON}.part" "${TREE_JSON}"
fi

EXISTING_SANCHEZ=$(find "${TA_RAW}/sanchez2022" -type f -name '*.txt' 2>/dev/null | wc -l | tr -d ' ')
if [[ "${EXISTING_SANCHEZ}" -ge 42 ]]; then
  echo "[SKIP] Sanchez 2022 (${EXISTING_SANCHEZ} TSV files already present)"
else
  echo "[GET]  Downloading 42 Sanchez 2022 entrainment TSV files..."
  python3 - "${TREE_JSON}" "${TA_RAW}/sanchez2022" <<'PY'
import json, subprocess, sys
from pathlib import Path
from urllib.parse import quote

tree_path, out_root = Path(sys.argv[1]), Path(sys.argv[2])
tree = json.loads(tree_path.read_text(encoding="utf-8")).get("tree", [])
prefix = "ENTRAINMENT-timeseries/"
files = [item["path"] for item in tree if item.get("type") == "blob" and item["path"].startswith(prefix) and item["path"].endswith(".txt")]
print(f"  Manifest lists {len(files)} entrainment .txt files")
for rel_full in files:
    rel = rel_full[len(prefix):]
    dest = out_root / rel
    if dest.exists() and dest.stat().st_size > 0:
        continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = "https://raw.githubusercontent.com/PGLSanchez/EMBL-files/master/" + quote(rel_full)
    subprocess.run(["curl", "-fL", "--retry", "3", "-sS", url, "-o", str(dest)], check=True)
print(f"  [OK] Sanchez 2022 complete ({len(files)} files)")
PY
fi

# 2. D2.3 Webb et al. (2016, eLife) — Zebrafish isolated single-cell Her1-YFP (CC-BY-4.0)
fetch_file \
  "https://cdn.elifesciences.org/articles/08438/elife-08438-fig1-data3-v2.xlsx" \
  "${TA_RAW}/webb2016_her1.xlsx" \
  "Webb 2016 Her1-YFP (.xlsx, 1.6 MB)"

# 3. D2.4 van Oostrom et al. (Nov 2026, Dev Cell) — Mouse tail & axioloid tracking (CC-BY-4.0)
fetch_file \
  "https://zenodo.org/api/records/23717093/files/vOostrom_Single-cell-Tracking_raw-files.zip/content" \
  "${TA_RAW}/vanoostrom2026.zip" \
  "van Oostrom 2026 Tracking (.zip, 5.5 MB)"

if [[ ! -d "${TA_RAW}/vanoostrom2026/vOostrom_Single-cell-Tracking_raw-files" ]]; then
  echo "[UNZIP] Extracting vanoostrom2026.zip ..."
  unzip -qo "${TA_RAW}/vanoostrom2026.zip" -d "${TA_RAW}/vanoostrom2026"
fi

echo ""
echo "=== Track B Empirical Datasets (~52 MB total) ==="

# 4. D3.2 Packer et al. (2019, Science) — C. elegans lineage-resolved atlas (CC-BY-4.0 / GEO)
fetch_file \
  "https://zenodo.org/api/records/7496490/files/packer19_small.h5ad/content" \
  "${TB_RAW}/packer19_small.h5ad" \
  "Packer 2019 C. elegans (.h5ad, 29 MB)"

fetch_file \
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE126nnn/GSE126954/suppl/GSE126954_cell_annotation.csv.gz" \
  "${TB_RAW}/packer19_annotation.csv.gz" \
  "Packer 2019 Annotations (.csv.gz, 2.7 MB)"

# 5. D3.5 Weinreb et al. (2020, Science) — LARRY clonal hematopoiesis (GEO GSE140802)
fetch_file \
  "https://kleintools.hms.harvard.edu/paper_websites/state_fate2020/stateFate_inVitro_metadata.txt.gz" \
  "${TB_RAW}/larry_metadata.txt.gz" \
  "Weinreb 2020 LARRY Metadata (.txt.gz, 2.1 MB)"

fetch_file \
  "https://kleintools.hms.harvard.edu/paper_websites/state_fate2020/stateFate_inVitro_clone_matrix.mtx.gz" \
  "${TB_RAW}/larry_clones.mtx.gz" \
  "Weinreb 2020 LARRY Clones (.mtx.gz, 0.2 MB)"

# 6. D3.4 Pijuan-Sala et al. (2019, Nature) — Mouse gastrulation erythroid (CC-BY-4.0)
fetch_file \
  "https://zenodo.org/api/records/15462498/files/adata.h5ad/content" \
  "${TB_RAW}/pijuansala19_adata.h5ad" \
  "Pijuan-Sala 2019 Gastrulation (.h5ad, 17.5 MB)"

echo ""
echo "=== All 6 empirical datasets verified and ready! ==="

#!/usr/bin/env python3
"""Inspect schemas, shapes, embeddings, batches, and metadata of all downloaded empirical datasets."""
import gzip
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.io import mmread

RAW = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/raw_data")
OUT = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/data")
OUT.mkdir(parents=True, exist_ok=True)


def inspect_h5(path: Path):
    info = {}
    with h5py.File(path, "r") as f:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                info[name] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
            elif isinstance(obj, h5py.Group):
                info[name + "/"] = {"attrs": {k: str(v)[:80] for k, v in obj.attrs.items()}}
        f.visititems(visitor)
    return info


print("=== 1. PACKER 2019 (C. elegans) h5ad ===")
p19_h5 = inspect_h5(RAW / "packer19_small.h5ad")
for k, v in sorted(p19_h5.items()):
    if any(k.startswith(pref) for pref in ["X", "obsm/", "layers/", "obs/", "var/", "uns/"]):
        if k.count("/") <= 2:
            print(f"  {k}: {v}")

print("\n=== 1b. PACKER 2019 GEO annotation ===")
p19_ann = pd.read_csv(RAW / "packer19_annotation.csv.gz", low_memory=False)
print("Shape:", p19_ann.shape)
print("Columns:", list(p19_ann.columns))
print("Head:\n", p19_ann.head(3).to_string())
for col in ["batch", "embryo.time.bin", "cell.type", "lineage"]:
    if col in p19_ann.columns:
        print(f"  nunique({col}) = {p19_ann[col].nunique()}, top5 = {p19_ann[col].value_counts().head(5).to_dict()}")

print("\n=== 2. LARRY 2020 (Hematopoiesis) ===")
larry_meta = pd.read_csv(RAW / "larry_metadata.txt.gz", sep="\t", low_memory=False)
print("Metadata shape:", larry_meta.shape)
print("Columns:", list(larry_meta.columns))
print("Head:\n", larry_meta.head(3).to_string())
for col in ["Library", "Time point", "Cell type annotation", "Starting population", "Well"]:
    if col in larry_meta.columns:
        print(f"  {col}: {larry_meta[col].value_counts().head(10).to_dict()}")
with gzip.open(RAW / "larry_clones.mtx.gz", "rb") as gz:
    clones = mmread(gz).tocsr()
print("Clone matrix shape:", clones.shape, "nnz:", clones.nnz)

print("\n=== 3. PIJUAN-SALA 2019 (Mouse Erythroid RNA Velocity) h5ad ===")
ps19_h5 = inspect_h5(RAW / "pijuansala19_adata.h5ad")
for k, v in sorted(ps19_h5.items()):
    if any(k.startswith(pref) for pref in ["X", "obsm/", "layers/", "obs/", "var/", "obsp/"]):
        if k.count("/") <= 2:
            print(f"  {k}: {v}")

summary = {
    "packer19_h5_keys": sorted(p19_h5.keys()),
    "packer19_ann_shape": list(p19_ann.shape),
    "packer19_ann_cols": list(p19_ann.columns),
    "larry_meta_shape": list(larry_meta.shape),
    "larry_meta_cols": list(larry_meta.columns),
    "larry_clones_shape": list(clones.shape),
    "larry_clones_nnz": int(clones.nnz),
    "pijuansala19_h5_keys": sorted(ps19_h5.keys()),
}
(OUT / "dataset_schemas.json").write_text(json.dumps(summary, indent=2))
print("\nSaved schema summary to data/dataset_schemas.json")

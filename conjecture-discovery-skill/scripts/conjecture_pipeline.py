#!/usr/bin/env python3
"""
Hardened Conjecture Discovery Pipeline CLI
==========================================
Implements the 5-stage Claude Conjectures-inspired discovery funnel with:
  1. Structured lead ingestion (`ingest-lead`)
  2. Two-stage deterministic hybrid deduplication (`dedup-triage`):
     - Pass 1: SHA-256 canonical fingerprint (`domain|entity_key|phenomenon_type`)
     - Pass 2: Auditable Token-Jaccard clustering with full `merged_lead_ids` lineage
     - Transparent multi-factor triage scoring
  3. Programmatic 5-gate adversarial audit enforcement (`record-audit`):
     - Any failure among Gates 1-4 -> forced `REJECTED`
     - `KNOWN_REDISCOVERY` passing Gates 1-4 -> routed to `CALIBRATION_REDISCOVERY`
     - `NOVEL` / `PARTIAL_EXTENSION` passing Gates 1-4 -> `PROMOTED_CONJECTURE`
  4. Campaign-wide Benjamini-Hochberg FDR correction + Markdown Catalog generation (`build-catalog`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "under",
    "over", "when", "where", "which", "their", "these", "those", "across",
    "between", "within", "using", "based", "model", "models", "data",
    "system", "systems", "effect", "effects", "shows", "show", "high", "low",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def norm_key(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "unknown"


def canonical_fingerprint(domain: str, entity_key: str, phenomenon_type: str) -> str:
    canonical = f"{norm_key(domain)}|{norm_key(entity_key)}|{norm_key(phenomenon_type)}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def tokenize(text: str) -> Set[str]:
    tokens = set(re.findall(r"[a-z0-9_]{3,}", text.lower()))
    return {t for t in tokens if t not in STOPWORDS}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def benjamini_hochberg(pvals: List[Optional[float]]) -> List[Optional[float]]:
    """Compute Benjamini-Hochberg FDR adjusted q-values preserving None entries."""
    indexed = [(i, p) for i, p in enumerate(pvals) if p is not None and not math.isnan(p)]
    qvals: List[Optional[float]] = [None] * len(pvals)
    m = len(indexed)
    if m == 0:
        return qvals
    indexed.sort(key=lambda x: x[1])
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank_rev]
        rank = rank_rev + 1
        q = min(running_min, p * m / rank)
        q = max(0.0, min(1.0, q))
        running_min = q
        qvals[orig_idx] = q
    return qvals


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_paths(campaign_dir: Path) -> Dict[str, Path]:
    return {
        "meta": campaign_dir / "campaign_meta.json",
        "leads": campaign_dir / "raw_leads.json",
        "triaged": campaign_dir / "triaged_candidates.json",
        "audits": campaign_dir / "adversarial_audits.json",
        "catalog_md": campaign_dir / "conjecture_catalog.md",
        "catalog_json": campaign_dir / "conjecture_catalog.json",
        "repro_dir": campaign_dir / "repro_scripts",
    }


def cmd_init(args: argparse.Namespace) -> None:
    cdir = Path(args.campaign_dir).resolve()
    cdir.mkdir(parents=True, exist_ok=True)
    paths = get_paths(cdir)
    paths["repro_dir"].mkdir(parents=True, exist_ok=True)

    meta = {
        "campaign_name": args.name,
        "domain": args.domain,
        "description": args.description or "",
        "created_at": utc_now(),
        "schema_version": "2.0-hardened",
    }
    save_json(paths["meta"], meta)
    if not paths["leads"].exists():
        save_json(paths["leads"], {"leads": []})
    if not paths["audits"].exists():
        save_json(paths["audits"], {"audits": []})
    print(f"[INIT] Campaign '{args.name}' initialized at {cdir}")


def cmd_ingest_lead(args: argparse.Namespace) -> None:
    cdir = Path(args.campaign_dir).resolve()
    paths = get_paths(cdir)
    if not paths["leads"].exists():
        raise FileNotFoundError(f"Campaign not initialized at {cdir}. Run `init` first.")

    if args.lead_json:
        lead_in = load_json(Path(args.lead_json))
    else:
        lead_in = {
            "title": args.title,
            "domain": args.domain,
            "entity_key": args.entity_key,
            "phenomenon_type": args.phenomenon_type,
            "tier": args.tier,
            "claim": args.claim,
            "evidence_summary": args.evidence_summary,
            "effect_size": args.effect_size,
            "p_value": args.p_value,
            "surprise_score": args.surprise_score,
            "falsifiability_score": args.falsifiability_score,
            "breadth_score": args.breadth_score,
            "source_files": args.source_files or [],
        }

    required = ["title", "domain", "entity_key", "phenomenon_type", "claim", "evidence_summary"]
    missing = [k for k in required if not lead_in.get(k)]
    if missing:
        raise ValueError(f"Lead missing required fields: {missing}")

    store = load_json(paths["leads"])
    leads = store["leads"]
    lead_id = lead_in.get("lead_id") or f"LEAD-{len(leads) + 1:05d}"

    fp = canonical_fingerprint(
        lead_in["domain"], lead_in["entity_key"], lead_in["phenomenon_type"]
    )
    record = {
        "lead_id": lead_id,
        "ingested_at": utc_now(),
        "tier": lead_in.get("tier", "T1_BLIND_SCAN"),
        "domain": lead_in["domain"],
        "entity_key": lead_in["entity_key"],
        "phenomenon_type": lead_in["phenomenon_type"],
        "fingerprint": fp,
        "title": lead_in["title"],
        "claim": lead_in["claim"],
        "evidence_summary": lead_in["evidence_summary"],
        "effect_size": float(lead_in.get("effect_size", 0.5)),
        "p_value": float(lead_in["p_value"]) if lead_in.get("p_value") is not None else None,
        "surprise_score": float(lead_in.get("surprise_score", 0.5)),
        "falsifiability_score": float(lead_in.get("falsifiability_score", 0.5)),
        "breadth_score": float(lead_in.get("breadth_score", 0.5)),
        "source_files": lead_in.get("source_files", []),
        "notes": lead_in.get("notes", ""),
    }
    leads.append(record)
    save_json(paths["leads"], store)
    print(f"[INGEST] {lead_id} | fp={fp} | tier={record['tier']} | {record['title']}")


def compute_triage_score(cluster_leads: List[Dict[str, Any]]) -> Tuple[float, Dict[str, float]]:
    """Transparent, auditable weighted triage score in [0, 1]."""
    max_effect = max(min(abs(l.get("effect_size", 0.0)), 3.0) / 3.0 for l in cluster_leads)
    max_surprise = max(min(max(l.get("surprise_score", 0.0), 0.0), 1.0) for l in cluster_leads)
    max_falsif = max(min(max(l.get("falsifiability_score", 0.0), 0.0), 1.0) for l in cluster_leads)
    max_breadth = max(min(max(l.get("breadth_score", 0.0), 0.0), 1.0) for l in cluster_leads)
    tiers = {l.get("tier", "T1") for l in cluster_leads}
    cross_tier_bonus = 1.0 if len(tiers) >= 2 else 0.3

    score = (
        0.28 * max_effect
        + 0.24 * max_surprise
        + 0.22 * max_falsif
        + 0.16 * max_breadth
        + 0.10 * cross_tier_bonus
    )
    breakdown = {
        "effect_norm": round(max_effect, 4),
        "surprise": round(max_surprise, 4),
        "falsifiability": round(max_falsif, 4),
        "breadth": round(max_breadth, 4),
        "cross_tier_bonus": round(cross_tier_bonus, 4),
    }
    return round(score, 4), breakdown


def cmd_dedup_triage(args: argparse.Namespace) -> None:
    cdir = Path(args.campaign_dir).resolve()
    paths = get_paths(cdir)
    leads = load_json(paths["leads"])["leads"]
    threshold = float(args.jaccard_threshold)

    # Pass 1: Deterministic SHA-256 fingerprint grouping
    fp_groups: Dict[str, List[Dict[str, Any]]] = {}
    for lead in leads:
        fp_groups.setdefault(lead["fingerprint"], []).append(lead)

    stage1_clusters = []
    for fp, grp in fp_groups.items():
        combined_text = " ".join(
            f"{l['title']} {l['claim']} {l['entity_key']} {l['phenomenon_type']}" for l in grp
        )
        stage1_clusters.append({
            "fingerprints": [fp],
            "domain": norm_key(grp[0]["domain"]),
            "leads": grp,
            "tokens": tokenize(combined_text),
            "merge_reasons": ["exact_sha256_fingerprint"] if len(grp) > 1 else [],
        })

    # Pass 2: Auditable Token-Jaccard near-duplicate clustering within same domain
    merged_clusters: List[Dict[str, Any]] = []
    for cl in stage1_clusters:
        matched = None
        best_sim = 0.0
        for existing in merged_clusters:
            if existing["domain"] != cl["domain"]:
                continue
            sim = jaccard(existing["tokens"], cl["tokens"])
            if sim >= threshold and sim > best_sim:
                best_sim = sim
                matched = existing
        if matched is not None:
            matched["fingerprints"].extend(cl["fingerprints"])
            matched["leads"].extend(cl["leads"])
            matched["tokens"] |= cl["tokens"]
            matched["merge_reasons"].append(f"jaccard={best_sim:.3f}>={threshold:.2f}")
        else:
            merged_clusters.append(cl)

    # Build triaged candidate list
    candidates = []
    for idx, cl in enumerate(merged_clusters, start=1):
        cl_leads = sorted(cl["leads"], key=lambda x: x["lead_id"])
        score, breakdown = compute_triage_score(cl_leads)
        rep = max(cl_leads, key=lambda x: (x.get("surprise_score", 0.0) + x.get("effect_size", 0.0)))
        candidates.append({
            "candidate_id": f"CAND-{idx:03d}",
            "representative_lead_id": rep["lead_id"],
            "merged_lead_ids": [l["lead_id"] for l in cl_leads],
            "fingerprints": sorted(set(cl["fingerprints"])),
            "merge_reasons": cl["merge_reasons"],
            "domain": rep["domain"],
            "entity_key": rep["entity_key"],
            "phenomenon_type": rep["phenomenon_type"],
            "tiers_observed": sorted({l["tier"] for l in cl_leads}),
            "title": rep["title"],
            "claim": rep["claim"],
            "triage_score": score,
            "score_breakdown": breakdown,
            "raw_p_values": [l["p_value"] for l in cl_leads if l.get("p_value") is not None],
        })

    candidates.sort(key=lambda c: (-c["triage_score"], c["representative_lead_id"]))
    for rank, cand in enumerate(candidates, start=1):
        cand["triage_rank"] = rank

    output = {
        "generated_at": utc_now(),
        "raw_lead_count": len(leads),
        "unique_candidate_count": len(candidates),
        "jaccard_threshold": threshold,
        "candidates": candidates,
    }
    save_json(paths["triaged"], output)
    print(
        f"[DEDUP-TRIAGE] {len(leads)} raw leads -> {len(candidates)} unique candidates "
        f"(Jaccard threshold={threshold})"
    )
    for c in candidates:
        print(
            f"  #{c['triage_rank']:02d} {c['candidate_id']} ({c['representative_lead_id']}, "
            f"merged={len(c['merged_lead_ids'])}) | score={c['triage_score']:.3f} | {c['title']}"
        )


def evaluate_five_gates(audit: Dict[str, Any], campaign_dir: Path) -> Tuple[str, List[str]]:
    """Programmatic 5-gate hard enforcement — cannot be overridden by narrative text."""
    reasons: List[str] = []

    g1 = bool(audit.get("null_model_pass", False))
    g2 = bool(audit.get("artifact_checklist_pass", False))
    g3 = bool(audit.get("orthogonal_evidence_pass", False))
    g4 = bool(audit.get("independent_repro_pass", False))
    novelty = str(audit.get("novelty_tier", "ARTIFACT_OR_FALSE")).strip().upper()

    if not g1:
        reasons.append("GATE1_FAIL:null_model_pass=False")
    if not g2:
        reasons.append("GATE2_FAIL:artifact_checklist_pass=False")
    if not g3:
        reasons.append("GATE3_FAIL:orthogonal_evidence_pass=False")
    if not g4:
        reasons.append("GATE4_FAIL:independent_repro_pass=False")

    repro_path_str = audit.get("repro_script_path", "")
    if g4:
        if not repro_path_str:
            reasons.append("GATE4_FAIL:missing_repro_script_path")
            g4 = False
        else:
            p = Path(repro_path_str)
            if not p.is_absolute():
                p = (campaign_dir / p).resolve()
            if not p.exists():
                reasons.append(f"GATE4_FAIL:repro_script_not_found({repro_path_str})")
                g4 = False

    if novelty not in {"NOVEL", "PARTIAL_EXTENSION", "KNOWN_REDISCOVERY", "ARTIFACT_OR_FALSE"}:
        reasons.append(f"GATE5_FAIL:invalid_novelty_tier({novelty})")
        return "REJECTED", reasons

    if novelty == "ARTIFACT_OR_FALSE":
        reasons.append("GATE5_FAIL:novelty_tier=ARTIFACT_OR_FALSE")
        return "REJECTED", reasons

    if not (g1 and g2 and g3 and g4):
        return "REJECTED", reasons

    if novelty == "KNOWN_REDISCOVERY":
        reasons.append("ROUTED_POSITIVE_CONTROL:KNOWN_REDISCOVERY")
        return "CALIBRATION_REDISCOVERY", reasons

    return "PROMOTED_CONJECTURE", reasons


def cmd_record_audit(args: argparse.Namespace) -> None:
    cdir = Path(args.campaign_dir).resolve()
    paths = get_paths(cdir)
    audit_in = load_json(Path(args.audit_json))

    required = ["candidate_id", "lead_id", "title", "claim", "auditor_notes"]
    missing = [k for k in required if not audit_in.get(k)]
    if missing:
        raise ValueError(f"Audit missing required fields: {missing}")

    verdict, gate_reasons = evaluate_five_gates(audit_in, cdir)

    store = load_json(paths["audits"]) if paths["audits"].exists() else {"audits": []}
    audits = [a for a in store["audits"] if a["candidate_id"] != audit_in["candidate_id"]]

    record = {
        "candidate_id": audit_in["candidate_id"],
        "lead_id": audit_in["lead_id"],
        "audited_at": utc_now(),
        "title": audit_in["title"],
        "claim": audit_in["claim"],
        "why_it_matters": audit_in.get("why_it_matters", ""),
        "evidence_summary": audit_in.get("evidence_summary", ""),
        "orthogonal_summary": audit_in.get("orthogonal_summary", ""),
        "failure_boundaries": audit_in.get("failure_boundaries", ""),
        "verification_protocol": audit_in.get("verification_protocol", ""),
        "closest_prior_art": audit_in.get("closest_prior_art", ""),
        "primary_p_value": float(audit_in["primary_p_value"]) if audit_in.get("primary_p_value") is not None else None,
        "perm_p_value": float(audit_in["perm_p_value"]) if audit_in.get("perm_p_value") is not None else None,
        "effect_size_summary": audit_in.get("effect_size_summary", ""),
        "replicate_unit": audit_in.get("replicate_unit", ""),
        "gates": {
            "null_model_pass": bool(audit_in.get("null_model_pass", False)),
            "artifact_checklist_pass": bool(audit_in.get("artifact_checklist_pass", False)),
            "orthogonal_evidence_pass": bool(audit_in.get("orthogonal_evidence_pass", False)),
            "independent_repro_pass": bool(audit_in.get("independent_repro_pass", False)),
            "novelty_tier": str(audit_in.get("novelty_tier", "ARTIFACT_OR_FALSE")).strip().upper(),
        },
        "artifact_checks": audit_in.get("artifact_checks", {}),
        "repro_script_path": audit_in.get("repro_script_path", ""),
        "auditor_notes": audit_in["auditor_notes"],
        "verdict": verdict,
        "gate_reasons": gate_reasons,
    }
    audits.append(record)
    audits.sort(key=lambda x: x["candidate_id"])
    store["audits"] = audits
    save_json(paths["audits"], store)
    print(
        f"[AUDIT] {record['candidate_id']} ({record['lead_id']}) -> {verdict} "
        f"| novelty={record['gates']['novelty_tier']} | {'; '.join(gate_reasons) or 'ALL_5_GATES_PASS'}"
    )


def fmt_p(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    if val < 1e-3:
        return f"{val:.2e}"
    return f"{val:.4f}"


def cmd_build_catalog(args: argparse.Namespace) -> None:
    cdir = Path(args.campaign_dir).resolve()
    paths = get_paths(cdir)
    meta = load_json(paths["meta"])
    leads_data = load_json(paths["leads"])
    triaged_data = load_json(paths["triaged"]) if paths["triaged"].exists() else {"candidates": []}
    audits_data = load_json(paths["audits"]) if paths["audits"].exists() else {"audits": []}
    audits = audits_data["audits"]

    # Apply campaign-wide BH-FDR across all audited candidates (and separately across promoted)
    all_primary_p = [a.get("primary_p_value") for a in audits]
    all_perm_p = [a.get("perm_p_value") for a in audits]
    q_primary_all = benjamini_hochberg(all_primary_p)
    q_perm_all = benjamini_hochberg(all_perm_p)

    for a, qp, qm in zip(audits, q_primary_all, q_perm_all):
        a["bh_fdr_primary_all"] = qp
        a["bh_fdr_perm_all"] = qm
        # Enforce FDR < 0.05 gate programmatically on promoted conjectures
        if a["verdict"] == "PROMOTED_CONJECTURE":
            if (qp is not None and qp >= 0.05) or (qm is not None and qm >= 0.05):
                a["verdict"] = "REJECTED"
                a["gate_reasons"].append(
                    f"GATE1_FDR_FAIL:q_primary={fmt_p(qp)},q_perm={fmt_p(qm)}"
                )

    promoted = [a for a in audits if a["verdict"] == "PROMOTED_CONJECTURE"]
    calibration = [a for a in audits if a["verdict"] == "CALIBRATION_REDISCOVERY"]
    rejected = [a for a in audits if a["verdict"] == "REJECTED"]

    for idx, p in enumerate(promoted, start=1):
        p["conjecture_id"] = f"CONJ-{idx:03d}"
    for idx, c in enumerate(calibration, start=1):
        c["calibration_id"] = f"CAL-{idx:03d}"
    for idx, r in enumerate(rejected, start=1):
        r["rejection_id"] = f"REJ-{idx:03d}"

    catalog_obj = {
        "campaign": meta,
        "built_at": utc_now(),
        "funnel_summary": {
            "raw_leads": len(leads_data["leads"]),
            "unique_candidates": len(triaged_data.get("candidates", [])),
            "audited": len(audits),
            "promoted_conjectures": len(promoted),
            "calibration_rediscoveries": len(calibration),
            "rejected_leads": len(rejected),
        },
        "promoted_conjectures": promoted,
        "calibration_rediscoveries": calibration,
        "rejected_leads": rejected,
    }
    save_json(paths["catalog_json"], catalog_obj)

    lines: List[str] = []
    lines.append(f"# Conjecture Catalog: {meta['campaign_name']}")
    lines.append("")
    lines.append(f"- **Domain:** {meta['domain']}")
    lines.append(f"- **Generated (UTC):** {catalog_obj['built_at']}")
    lines.append(
        f"- **Discovery Funnel:** `{len(leads_data['leads'])}` raw leads → "
        f"`{len(triaged_data.get('candidates', []))}` deduplicated candidates → "
        f"`{len(audits)}` independently audited → "
        f"**`{len(promoted)}` promoted conjectures**, "
        f"**`{len(calibration)}` positive calibration rediscoveries**, "
        f"**`{len(rejected)}` falsified/rejected leads**."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Summary Table of Promoted Conjectures")
    lines.append("")
    if promoted:
        lines.append("| ID | Novelty | Replicate Unit | Key Effect | Primary $p$ / BH-FDR $q$ | Perm $p$ / BH-FDR $q$ | Title |")
        lines.append("| :--- | :---: | :--- | :--- | :---: | :---: | :--- |")
        for p in promoted:
            lines.append(
                f"| **{p['conjecture_id']}** | `{p['gates']['novelty_tier']}` | "
                f"{p.get('replicate_unit', 'N/A')} | {p.get('effect_size_summary', 'N/A')} | "
                f"`{fmt_p(p.get('primary_p_value'))}` / `{fmt_p(p.get('bh_fdr_primary_all'))}` | "
                f"`{fmt_p(p.get('perm_p_value'))}` / `{fmt_p(p.get('bh_fdr_perm_all'))}` | "
                f"{p['title']} |"
            )
    else:
        lines.append("_No candidates passed all five programmatic hard gates._")
    lines.append("")

    lines.append("## 2. Standardized Conjecture Cards")
    lines.append("")
    for p in promoted:
        lines.append(f"### {p['conjecture_id']}: {p['title']}")
        lines.append(
            f"- **Source Candidate / Lead:** `{p['candidate_id']}` (`{p['lead_id']}`) | "
            f"**Novelty Tier:** `{p['gates']['novelty_tier']}` | "
            f"**Repro Script:** `{p['repro_script_path']}`"
        )
        lines.append(f"- **1. Specific Falsifiable Claim:** {p['claim']}")
        lines.append(
            f"- **2. Orthogonal Evidence & Statistics:** {p['evidence_summary']} "
            f"(Orthogonal check: {p['orthogonal_summary']}; "
            f"Primary $p={fmt_p(p.get('primary_p_value'))}$, BH-FDR $q={fmt_p(p.get('bh_fdr_primary_all'))}$; "
            f"Permutation $p={fmt_p(p.get('perm_p_value'))}$, BH-FDR $q={fmt_p(p.get('bh_fdr_perm_all'))}$)."
        )
        lines.append(f"- **3. Why It Matters (vs. Prior Art):** {p['why_it_matters']} _Closest prior art:_ {p.get('closest_prior_art', 'N/A')}")
        lines.append(f"- **4. Explicit Failure Boundaries & Limitations:** {p['failure_boundaries']}")
        lines.append(f"- **5. Decisive Falsification / Follow-Up Protocol:** {p['verification_protocol']}")
        lines.append(f"- **Independent Red-Team Auditor Verdict Notes:** {p['auditor_notes']}")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 3. Positive Calibration Log (`CALIBRATION_REDISCOVERY`)")
    lines.append("")
    lines.append("_Verified true biological/mathematical laws independently recovered by the blinded discovery pipeline, proving recall sensitivity without inflating novelty._")
    lines.append("")
    if calibration:
        lines.append("| Cal ID | Lead | Title | Primary $p$ | Closest Prior Art | Auditor Notes |")
        lines.append("| :--- | :--- | :--- | :---: | :--- | :--- |")
        for c in calibration:
            lines.append(
                f"| `{c['calibration_id']}` | `{c['lead_id']}` | {c['title']} | "
                f"`{fmt_p(c.get('primary_p_value'))}` | {c.get('closest_prior_art', 'N/A')} | {c['auditor_notes']} |"
            )
    else:
        lines.append("_None recorded._")
    lines.append("")

    lines.append("## 4. Falsification & Rejection Accountability Log (`REJECTED`)")
    lines.append("")
    lines.append("_Leads actively falsified or blocked by the 5 programmatic hard gates, proving specificity against numerical artifacts and false positives._")
    lines.append("")
    if rejected:
        lines.append("| Rej ID | Lead | Title | Failed Gate(s) | Primary $p$ / BH-FDR $q$ | Falsification Evidence |")
        lines.append("| :--- | :--- | :--- | :--- | :---: | :--- |")
        for r in rejected:
            lines.append(
                f"| `{r['rejection_id']}` | `{r['lead_id']}` | {r['title']} | "
                f"`{', '.join(r['gate_reasons'])}` | "
                f"`{fmt_p(r.get('primary_p_value'))}` / `{fmt_p(r.get('bh_fdr_primary_all'))}` | "
                f"{r['auditor_notes']} |"
            )
    else:
        lines.append("_None recorded._")
    lines.append("")

    paths["catalog_md"].write_text("\n".join(lines), encoding="utf-8")
    print(
        f"[CATALOG] Wrote {paths['catalog_md']} | "
        f"promoted={len(promoted)}, calibration={len(calibration)}, rejected={len(rejected)}"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hardened Conjecture Discovery Pipeline CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize a campaign workspace")
    p_init.add_argument("--campaign-dir", required=True)
    p_init.add_argument("--name", required=True)
    p_init.add_argument("--domain", required=True)
    p_init.add_argument("--description", default="")
    p_init.set_defaults(func=cmd_init)

    p_ing = sub.add_parser("ingest-lead", help="Ingest a structured lead")
    p_ing.add_argument("--campaign-dir", required=True)
    p_ing.add_argument("--lead-json", help="Path to JSON file describing the lead")
    p_ing.add_argument("--title")
    p_ing.add_argument("--domain")
    p_ing.add_argument("--entity-key")
    p_ing.add_argument("--phenomenon-type")
    p_ing.add_argument("--tier", default="T1_BLIND_SCAN")
    p_ing.add_argument("--claim")
    p_ing.add_argument("--evidence-summary")
    p_ing.add_argument("--effect-size", type=float, default=0.5)
    p_ing.add_argument("--p-value", type=float, default=None)
    p_ing.add_argument("--surprise-score", type=float, default=0.5)
    p_ing.add_argument("--falsifiability-score", type=float, default=0.5)
    p_ing.add_argument("--breadth-score", type=float, default=0.5)
    p_ing.add_argument("--source-files", nargs="*", default=[])
    p_ing.set_defaults(func=cmd_ingest_lead)

    p_dedup = sub.add_parser("dedup-triage", help="Deduplicate and triage raw leads")
    p_dedup.add_argument("--campaign-dir", required=True)
    p_dedup.add_argument("--jaccard-threshold", type=float, default=0.55)
    p_dedup.set_defaults(func=cmd_dedup_triage)

    p_aud = sub.add_parser("record-audit", help="Record an independent 5-gate adversarial audit")
    p_aud.add_argument("--campaign-dir", required=True)
    p_aud.add_argument("--audit-json", required=True)
    p_aud.set_defaults(func=cmd_record_audit)

    p_cat = sub.add_parser("build-catalog", help="Build Markdown & JSON Conjecture Catalog")
    p_cat.add_argument("--campaign-dir", required=True)
    p_cat.set_defaults(func=cmd_build_catalog)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

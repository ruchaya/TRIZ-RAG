from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "summary"
OUT.mkdir(parents=True, exist_ok=True)

# S3/S4 controlled experiment
src = ROOT / "results" / "generation" / "Qwen_S3_S4_CPU_results.xlsx"
df = pd.read_excel(src, sheet_name="All_Solutions", header=4)
df = df[df["System"].isin(["S3", "S4"])].copy()
rows = []
for system in ["S3", "S4"]:
    d = df[df["System"] == system]
    runtime = d.groupby(["TC", "Replicate label"])["Run seconds"].first()
    mechanism = d.groupby("TC")["Mechanism"].nunique()
    sources = d.groupby(["TC", "Replicate label"])["Cited identifier"].nunique()
    rows.append({
        "system": system,
        "condition": "Local LLM + evidence" if system == "S3" else "Local TRIZ-RAG + Local LLM",
        "model": "Qwen2.5-3B-Instruct Q4_K_M",
        "tc_count": d["TC"].nunique(),
        "replicate_labels": d["Replicate label"].nunique(),
        "concepts": len(d),
        "valid_runs": len(runtime),
        "mean_runtime_s": runtime.mean(),
        "sd_runtime_s": runtime.std(ddof=1),
        "mean_unique_mechanisms_per_tc": mechanism.mean(),
        "sd_unique_mechanisms_per_tc": mechanism.std(ddof=1),
        "mean_unique_sources_per_run": sources.mean(),
        "sd_unique_sources_per_run": sources.std(ddof=1),
        "packet_sha256": d["Packet SHA-256"].dropna().iloc[0],
    })
pd.DataFrame(rows).to_csv(OUT / "s3_s4_summary.csv", index=False)

s3_run = df[df.System == "S3"].groupby(["TC", "Replicate label"])["Run seconds"].first()
s4_run = df[df.System == "S4"].groupby(["TC", "Replicate label"])["Run seconds"].first()
s3_mech = df[df.System == "S3"].groupby("TC")["Mechanism"].nunique()
s4_mech = df[df.System == "S4"].groupby("TC")["Mechanism"].nunique()
s3_src = df[df.System == "S3"].groupby(["TC", "Replicate label"])["Cited identifier"].nunique()
s4_src = df[df.System == "S4"].groupby(["TC", "Replicate label"])["Cited identifier"].nunique()

tests = []
for label, a, b in [
    ("S4 vs S3 runtime per run", s4_run, s3_run),
    ("S4 vs S3 exact-string mechanism diversity per TC", s4_mech, s3_mech),
    ("S4 vs S3 unique cited sources per run", s4_src, s3_src),
]:
    stat, p = wilcoxon(a.loc[b.index].values, b.values)
    tests.append({"comparison": label, "n_pairs": len(b), "statistic": stat, "p_value": p})
pd.DataFrame(tests).to_csv(OUT / "s3_s4_paired_tests.csv", index=False)

# S1/S2 inventory
s12 = pd.read_csv(ROOT / "results" / "generation" / "S1_S2_GPT56_raw_outputs.csv")
s12.groupby("System").agg(
    outputs=("Solution text", "size"),
    problems=("TC", "nunique"),
    replicate_labels=("Seed", "nunique"),
).reset_index().to_csv(OUT / "s1_s2_summary.csv", index=False)

# Human expert retrieval metrics (Alexey N. Ruchay and Vladimir I. Kolpakov).
expert_dir = ROOT / "supplementary" / "Supplementary_File_S4_Human_Expert_Validation"
pd.read_csv(expert_dir / "retrieval_metrics_expert.csv").to_csv(OUT / "retrieval_metrics_expert.csv", index=False)
pd.read_csv(expert_dir / "inter_rater_agreement.csv").to_csv(OUT / "inter_rater_agreement.csv", index=False)

# Corpus counts and frozen 2006-2025 subset
corpus = []
for dtype, filename in [("publication", "plf_publications_merged.csv"), ("patent", "plf_patents_final_clean.csv")]:
    d = pd.read_csv(ROOT / "data" / "raw" / filename)
    year = pd.to_numeric(d["Year"], errors="coerce")
    inside = year.between(2006, 2025, inclusive="both")
    corpus.append({
        "document_type": dtype,
        "raw_records": len(d),
        "year_min": int(year.min()),
        "year_max": int(year.max()),
        "records_2006_2025": int(inside.sum()),
        "outside_2006_2025": int((~inside).sum()),
    })
pd.DataFrame(corpus).to_csv(OUT / "corpus_counts.csv", index=False)

print(f"Wrote summaries to {OUT}")

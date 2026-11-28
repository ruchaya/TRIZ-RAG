from __future__ import annotations
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

s = pd.read_csv(ROOT / "results" / "summary" / "s3_s4_summary.csv")
fig, ax = plt.subplots(figsize=(7.2, 4.8))
ax.bar(s["system"], s["mean_unique_mechanisms_per_tc"], yerr=s["sd_unique_mechanisms_per_tc"], capsize=5)
ax.set_ylabel("Unique mechanism strings per TC (out of 15)")
ax.set_title("Mechanism diversity in the controlled S3/S4 experiment")
ax.set_ylim(0, 16)
ax.grid(axis="y", linestyle="--", alpha=0.35)
fig.tight_layout()
fig.savefig(OUT / "Figure_S3_S4_mechanism_diversity_regenerated.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Wrote figures to {OUT}")

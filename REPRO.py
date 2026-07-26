"""Reproduce the clock-score reduction reported in Sarkar et al. 2020, transparently,
per donor and cell type, before critiquing its interpretation (addresses reviewer point:
"reproduce the original result openly before questioning what it means").

Uses the pre-computed dnamage (Horvath pan-tissue) and dnamageskinbloodclock (Horvath
skin & blood) columns already present in the deposited GEO metadata - i.e. the actual
values reported/used by the original authors, not our own recomputation - so this plot
is a direct, uncontestable check that our pipeline is grounded in the real reported effect.
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

meta = pd.read_csv("GSE142439_full_metadata_clean.csv")

clocks = {
    "dnamage": "Horvath Pan-Tissue clock",
    "dnamageskinbloodclock": "Horvath Skin & Blood clock",
}

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
summary_rows = []

for ax, (col, label) in zip(axes, clocks.items()):
    wide = meta.pivot(index="individual", columns="treatmentstatus", values=col)
    wide = wide.dropna(subset=["Normal", "Treated"])
    cell_type = meta.drop_duplicates("individual").set_index("individual")["cell type"]
    wide["cell_type"] = cell_type.reindex(wide.index)
    delta = wide["Treated"] - wide["Normal"]

    colors = {"skin fibroblasts": "tab:blue", "vein endothelial cells": "tab:red"}
    for ind, row in wide.iterrows():
        c = colors.get(row["cell_type"], "gray")
        ax.plot([0, 1], [row["Normal"], row["Treated"]], "-o", color=c, alpha=0.8)
        ax.text(1.05, row["Treated"], f"#{ind}", fontsize=8, va="center")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Normal", "Treated"])
    ax.set_ylabel(f"{label} (years)")
    n_decrease = (delta < 0).sum()
    t_stat, p_paired = stats.ttest_rel(wide["Normal"], wide["Treated"])
    ax.set_title(f"{label}\nmean Δ={delta.mean():.2f}y, {n_decrease}/{len(delta)} decreased, "
                 f"paired t-test P={p_paired:.4f}", fontsize=10)
    for ct, c in colors.items():
        ax.plot([], [], "-o", color=c, label=ct)
    ax.legend(fontsize=8, loc="upper left")

    summary_rows.append({
        "clock": label, "n_donors": len(delta), "mean_delta_years": delta.mean(),
        "median_delta_years": delta.median(), "n_decreased": n_decrease,
        "paired_t_p": p_paired,
    })
    print(f"\n{label}:")
    print(wide[["Normal", "Treated", "cell_type"]].assign(delta=delta).to_string())

plt.suptitle("Reproduction of reported Horvath clock changes in GSE142439\n"
             "(pre-computed values from the deposited GEO metadata, not recomputed)", fontsize=12)
plt.tight_layout()
plt.savefig("Reproduction_Original_Clock_Effect.png", dpi=300)

summary = pd.DataFrame(summary_rows)
summary.to_csv("reproduction_original_clock_effect_summary.csv", index=False)
print("\n" + "=" * 70)
print(summary.to_string(index=False))
print("\nSaved: Reproduction_Original_Clock_Effect.png, reproduction_original_clock_effect_summary.csv")

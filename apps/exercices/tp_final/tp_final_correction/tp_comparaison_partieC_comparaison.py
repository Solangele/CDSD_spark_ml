import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


with open("sklearn_results.json") as f:
    sk = json.load(f)

with open("spark_results.json") as f:
    sp = json.load(f)


reg_data = {
    "Aspect": [
        "Temps d'entraînement (s)",
        "MAE (hg/ha)",
        "RMSE (hg/ha)",
        "R²"
    ],
    "Scikit-learn": [
        f"{sk['regression']['time']:.2f} s",
        f"{sk['regression']['mae']:,.0f}",
        f"{sk['regression']['rmse']:,.0f}",
        f"{sk['regression']['r2']:.4f}"
    ],
    "Spark MLlib": [
        f"{sp['regression']['time']:.2f} s",
        f"{sp['regression']['mae']:,.0f}",
        f"{sp['regression']['rmse']:,.0f}",
        f"{sp['regression']['r2']:.4f}"
    ],
}

df_reg = pd.DataFrame(reg_data)
print(df_reg.to_string(index=False))


clf_data = {
    "Aspect": [
        "Temps d'entraînement (s)",
        "Accuracy",
        "F1-score"
    ],
    "Scikit-learn": [
        f"{sk['classification']['time']:.2f} s",
        f"{sk['classification']['accuracy']:.4f}",
        f"{sk['classification']['f1']:.4f}"
    ],
    "Spark MLlib": [
        f"{sp['classification']['time']:.2f} s",
        f"{sp['classification']['accuracy']:.4f}",
        f"{sp['classification']['f1']:.4f}"
    ],
}

df_clf = pd.DataFrame(clf_data)
print(df_clf.to_string(index=False))

fig = plt.figure(figsize=(16, 10))
fig.suptitle("Scikit-learn vs Spark MLlib", fontsize=15, fontweight="bold")
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

frameworks = ["Scikit-learn", "Spark MLlib"]
colors = ["steelblue", "coral"]

# MAE
ax1 = fig.add_subplot(gs[0, 0])
vals = [sk["regression"]["mae"], sp["regression"]["mae"]]
bars = ax1.bar(frameworks, vals, color=colors)
ax1.set_title("Régression — MAE")
ax1.set_ylabel("hg/ha")
for bar, v in zip(bars, vals):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
             f"{v:,.0f}", ha="center", va="bottom", fontsize=9)

# RMSE
ax2 = fig.add_subplot(gs[0, 1])
vals = [sk["regression"]["rmse"], sp["regression"]["rmse"]]
bars = ax2.bar(frameworks, vals, color=colors)
ax2.set_title("Régression — RMSE")
ax2.set_ylabel("hg/ha")
for bar, v in zip(bars, vals):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
             f"{v:,.0f}", ha="center", va="bottom", fontsize=9)

# R²
ax3 = fig.add_subplot(gs[0, 2])
vals = [sk["regression"]["r2"], sp["regression"]["r2"]]
bars = ax3.bar(frameworks, vals, color=colors)
ax3.set_title("Régression — R²")
ax3.set_ylim(0, 1.1)
for bar, v in zip(bars, vals):
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{v:.4f}", ha="center", va="bottom", fontsize=9)

# Accuracy
ax4 = fig.add_subplot(gs[1, 0])
vals = [sk["classification"]["accuracy"], sp["classification"]["accuracy"]]
bars = ax4.bar(frameworks, vals, color=colors)
ax4.set_title("Classification — Accuracy")
ax4.set_ylim(0, 1.1)
for bar, v in zip(bars, vals):
    ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{v:.4f}", ha="center", va="bottom", fontsize=9)

# F1
ax5 = fig.add_subplot(gs[1, 1])
vals = [sk["classification"]["f1"], sp["classification"]["f1"]]
bars = ax5.bar(frameworks, vals, color=colors)
ax5.set_title("Classification — F1-score")
ax5.set_ylim(0, 1.1)
for bar, v in zip(bars, vals):
    ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{v:.4f}", ha="center", va="bottom", fontsize=9)

plt.savefig("comparaison_sklearn_vs_spark.png", dpi=120, bbox_inches="tight")
plt.show()
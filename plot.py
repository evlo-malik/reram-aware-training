"""Plot seed-level accuracy from the saved IBM AIHWKit benchmark."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

folder = Path(__file__).resolve().parent / "results"
report = json.loads((folder / "experiment.json").read_text())
arms = [
    ("ideal_training", "Ideal arithmetic", "#405369", "o"),
    ("converter_aware", "Converter-aware", "#B66412", "s"),
    ("noise_aware", "Converter + weight noise", "#176F69", "D"),
]
reads = [
    ("digital", "", "Digital"),
    ("converters_only", "", "Converters\nonly"),
    ("reram", 1, "1 second"),
    ("reram", 86400, "24 hours"),
    ("reram", 172800, "48 hours"),
]
lookup = {(a["arm"], a["evaluation"], a["seconds"]): a for a in report["summary"]}

fig, ax = plt.subplots(figsize=(8.3, 4.4), layout="constrained")
for idx, (arm, label, color, marker) in enumerate(arms):
    series = [lookup[(arm, mode, seconds)] for mode, seconds, _ in reads]
    xpos = [i + (idx - 1) * 0.17 for i in range(len(series))]
    ax.errorbar(
        xpos, [s["accuracy_mean"] for s in series],
        yerr=[s["accuracy_sd_across_training_seeds"] for s in series],
        fmt=marker, linestyle="none", color=color, markersize=6, capsize=3.4, label=label,
    )
ax.axvline(1.5, linewidth=1, color="#D6DCE0")
ax.yaxis.set_major_locator(MultipleLocator(0.01))
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.set_xticks(range(len(reads)), [label for _, _, label in reads])
ax.set_ylabel("Test accuracy (mean ± 1 SD across seeds)")
ax.set_title("Wearable activity recognition under simulated ReRAM retention", loc="left", pad=12)
ax.grid(axis="y", color="#E6E9EB")
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.17), frameon=False, ncols=3, fontsize=9)
fig.savefig(folder / "accuracy.png", dpi=180)

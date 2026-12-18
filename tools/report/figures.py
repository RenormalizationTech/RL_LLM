"""Render the report figures from the public aggregate data."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("docs/figures")
INK = "#142e3a"
TEAL = "#007568"
RUST = "#bd4b2d"
GRAY = "#516a78"
plt.rcParams.update(
    {
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "grid.color": "#dce5e5",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 18,
        "axes.labelpad": 10,
    }
)


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(ROOT / f"{name}.png", dpi=180, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)


def bars(labels, counts, total, title, name):
    fig, ax = plt.subplots(figsize=(8, 2.7))
    y = np.arange(len(labels))
    rates = 100 * np.array(counts) / total
    ax.barh(y, rates, color=[GRAY] + [TEAL] * (len(y) - 1), height=0.52)
    for i, (count, rate) in enumerate(zip(counts, rates, strict=True)):
        ax.text(rate + max(rates) * 0.03, i, f"{count}/{total}   {rate:.1f}%", va="center")
    ax.set(yticks=y, yticklabels=labels, xlabel=title, xlim=(0, max(rates) * 1.48))
    ax.invert_yaxis()
    ax.grid(axis="x")
    save(fig, name)


# Historical tables in docs/rlvr_experiments.md and docs/rlaif.md §12.
bars(
    ["Starting policy", "Rank 8", "Rank 32"], [8, 21, 31], 256, "Exact normal ordering (%)", "rank"
)
bars(
    ["1,024", "1,536", "2,048", "3,072", "4,096"],
    [0, 0, 2, 69, 92],
    128,
    "Base exact accuracy (%) by token budget",
    "budget",
)

results = read("results")
fig, ax = plt.subplots(figsize=(9, 3.4))
for j, (policy, label, color) in enumerate(
    [
        ("base", "Base", GRAY),
        ("grpo-seed1", "GRPO 1", TEAL),
        ("ppo", "PPO", RUST),
        ("grpo-seed2", "GRPO 2", "#5860ad"),
        ("within-usable", "Usable shuffle", "#ac7713"),
    ]
):
    panels = ["Online", "Validation", "Follow-up", "Controls"]
    points = {
        panels.index(r["panel"]): 100 * int(r["exact"]) / int(r["draws"])
        for r in results
        if r["panel"] in panels and r["policy"] == policy
    }
    ax.scatter(
        [i + (j - 2) * 0.125 for i in points],
        list(points.values()),
        color=color,
        marker=["o", "D", "s", "^", "X"][j],
        s=95,
        label=label,
    )
ax.set(
    xticks=range(4),
    xticklabels=[
        "Online\n32 problems",
        "Validation\n128 problems",
        "Follow-up\n128 problems",
        "Controls\n128 problems",
    ],
    ylabel="Exact accuracy (%)",
    ylim=(35, 80),
)
ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False, fontsize=10)
ax.grid(axis="y")
save(fig, "panels")

fig, ax = plt.subplots(figsize=(8, 4.6))
contrasts = {r["contrast"]: r for r in read("contrasts") if r["panel"] == "Controls"}
labels = {
    "grpo-seed1": "GRPO 1",
    "format-only": "Format only",
    "grpo-seed2": "GRPO 2",
    "fully-shuffled": "Full shuffle",
    "within-usable": "Usable shuffle",
}
labels["base"] = "Base"
pairs = list(contrasts)
for i, key in enumerate(pairs):
    r = contrasts[key]
    low, point, high = [float(r[k]) for k in ("low", "points", "high")]
    color = TEAL if point > 0 else RUST
    ax.plot([low, high], [i, i], lw=3, color=color)
    ax.scatter(point, i, s=90, color=color)
    ax.text(26, i, f"{point:+.2f}", va="center", color=color, fontweight="bold")
ax.axvline(0, color=INK, lw=1)
ax.set(
    yticks=range(len(pairs)),
    yticklabels=[" − ".join(labels[k] for k in pair.split("_minus_")) for pair in pairs],
    xlim=(-26, 34),
    xlabel="Difference in percentage points, 95% paired intervals",
)
ax.invert_yaxis()
ax.grid(axis="x")
save(fig, "effects")

fig, ax = plt.subplots(figsize=(8, 3))
for i, (_label, policy) in enumerate(
    [
        ("Base", "base"),
        ("GRPO 1", "grpo-seed1"),
        ("Usable shuffle", "within-usable"),
        ("Format only*", "format-only"),
    ]
):
    for panel, color, marker in [("reserved", TEAL, "o"), ("unreserved", RUST, "s")]:
        row = next(r for r in results if r["panel"] == panel and r["policy"] == policy)
        pct = 100 * int(row["usable"]) / int(row["draws"])
        ax.scatter(
            pct, i, color=color, marker=marker, s=100, label=panel.capitalize() if i == 0 else None
        )
        ax.text(pct + 2, i, f"{pct:.1f}%", va="center")
ax.set(
    yticks=range(4),
    yticklabels=["Base", "GRPO 1", "Usable shuffle", "Format only*"],
    xlim=(-3, 110),
    xlabel="Parsed and uncapped answers (%)",
)
ax.invert_yaxis()
ax.grid(axis="x")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
save(fig, "reservation")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.1), layout="constrained")
for ax, key, title in zip(
    axes,
    ["mixed_groups", "reference_kl"],
    ["Mixed groups out of four", "Post-update reference KL"],
    strict=True,
):
    for arm, color in [("grpo", TEAL), ("ppo", RUST)]:
        values = [float(r[key]) for r in read("training") if r["arm"] == arm]
        ax.plot(
            range(1, 13),
            values,
            "o-" if arm == "grpo" else "s--",
            color=color,
            label=arm.upper(),
            markersize=5,
        )
    ax.set(xlabel="Update", xticks=[1, 3, 6, 9, 12])
    ax.set_title(title)
    ax.grid(axis="y")
axes[0].set(yticks=range(5), ylim=(-0.15, 4.3))
axes[1].legend(frameon=False)
save(fig, "training")

# Paired response transitions from the six-policy table in docs/rlaif.md.
section = Path("docs/rlaif.md").read_text().split("### Paired response transitions\n")[1]
rows = [
    [cell.strip().replace("−", "-") for cell in line.strip("|").split("|")]
    for line in section.split("\n\n")[1].splitlines()[2:]
]
values = np.array([row[1:] for row in rows], dtype=int)
if not np.array_equal(values[:, :3].sum(axis=1), values[:, 3]):
    raise ValueError("Transition counts do not sum to the reported net changes")
fig, ax = plt.subplots(figsize=(8, 3.1))
ax.imshow(values, cmap="BrBG", vmin=-24, vmax=24, aspect="auto")
ax.set_xticks(range(4), ["Usable, wrong", "Capped", "Malformed", "Net exact"])
ax.set_yticks(range(len(rows)), [row[0] for row in rows])
ax.xaxis.tick_top()
ax.axvline(2.5, color="white", linewidth=4)
for (i, j), value in np.ndenumerate(values):
    ax.text(
        j,
        i,
        f"{value:+d}",
        ha="center",
        va="center",
        color="white" if abs(value) >= 16 else INK,
        weight="bold",
    )
save(fig, "transitions")

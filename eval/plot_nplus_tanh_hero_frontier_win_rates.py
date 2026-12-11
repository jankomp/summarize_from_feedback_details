#!/usr/bin/env python3
"""Plot full-query N+ TL;DR frontier judge win rates against SFT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick


OUTPUT_DIR = Path("eval/images")
OUTPUT_STEM = "nplus_tanh_hero_frontier_win_rates"


@dataclass(frozen=True)
class PairwiseResult:
    method: str
    wins: int
    losses: int
    ties: int
    color: str

    @property
    def n(self) -> int:
        return self.wins + self.losses + self.ties

    @property
    def win_rate(self) -> float:
        return self.wins / self.n

    @property
    def loss_rate(self) -> float:
        return self.losses / self.n

    @property
    def tie_rate(self) -> float:
        return self.ties / self.n

    @property
    def net_improvement(self) -> float:
        return self.win_rate - self.loss_rate


RESULTS = [
    PairwiseResult("Proxy", 653, 330, 17, "#8f8f8f"),
    PairwiseResult("Vanilla", 655, 269, 76, "#4c78a8"),
    PairwiseResult("Naive", 764, 206, 30, "#f58518"),
    PairwiseResult("Residual", 775, 192, 33, "#54a24b"),
]


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    labels = [result.method for result in RESULTS]
    values = [result.net_improvement for result in RESULTS]
    colors = [result.color for result in RESULTS]

    fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    bars = ax.bar(labels, values, color=colors, edgecolor="#333333", linewidth=0.7, width=0.68)

    ax.axhline(0, color="#333333", linewidth=1.0)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Net win-rate margin over SFT")
    ax.set_title("Frontier judge preference against SFT")

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    for bar, result in zip(bars, RESULTS):
        x = bar.get_x() + bar.get_width() / 2
        y = bar.get_height()
        ax.text(
            x,
            y + 0.046,
            f"{result.win_rate:.1%}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
        ax.text(
            x,
            y + 0.021,
            f"W-L-T: {result.wins}-{result.losses}-{result.ties}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color="#444444",
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = OUTPUT_DIR / f"{OUTPUT_STEM}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

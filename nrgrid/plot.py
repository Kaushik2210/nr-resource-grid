"""Drawing the resource grid with matplotlib.

Colours follow the Okabe-Ito palette, which stays distinguishable for
the common forms of colour blindness. Pilots (DMRS) use the darker shade
of their channel's colour so the "data + its pilots" pairs read together.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from .grid import RE
from .numerology import SUBCARRIERS_PER_PRB, SYMBOLS_PER_SLOT, Numerology

STYLE = {
    RE.EMPTY: ("#F2F2F2", "Unused"),
    RE.PDCCH: ("#E69F00", "PDCCH (control)"),
    RE.PDCCH_DMRS: ("#8C5A00", "PDCCH DMRS"),
    RE.PDSCH: ("#56B4E9", "PDSCH (data)"),
    RE.PDSCH_DMRS: ("#0072B2", "PDSCH DMRS (pilots)"),
    RE.DMRS_RESERVED: ("#B8C7D3", "DMRS, other CDM group (no data)"),
    RE.PSS: ("#009E73", "PSS"),
    RE.SSS: ("#F0E442", "SSS"),
    RE.PBCH: ("#CC79A7", "PBCH"),
    RE.PBCH_DMRS: ("#7A3E63", "PBCH DMRS"),
    RE.SSB_ZERO: ("#F7DCEA", "SSB, set to zero"),
}
CMAP = ListedColormap([STYLE[re][0] for re in RE])


def _draw(ax, grid, row_start=0, re_lines=False):
    ax.imshow(grid, cmap=CMAP, vmin=0, vmax=len(RE) - 1, origin="lower", aspect="auto",
              interpolation="nearest",
              extent=(-0.5, SYMBOLS_PER_SLOT - 0.5, row_start - 0.5, row_start + grid.shape[0] - 0.5))
    ax.set_xticks(range(SYMBOLS_PER_SLOT))
    ax.set_xlabel("OFDM symbol in slot")
    ax.set_xticks(np.arange(-0.5, SYMBOLS_PER_SLOT), minor=True)
    ax.grid(which="minor", axis="x", color="white", linewidth=1.2)
    if re_lines:
        ax.set_yticks(np.arange(row_start - 0.5, row_start + grid.shape[0]), minor=True)
        ax.grid(which="minor", axis="y", color="white", linewidth=0.6)
        # Thicker lines at PRB boundaries.
        for b in range(row_start, row_start + grid.shape[0] + 1, SUBCARRIERS_PER_PRB):
            ax.axhline(b - 0.5, color="#333333", linewidth=1.2)
    ax.tick_params(which="minor", length=0)


def plot_slot(grid: np.ndarray, num: Numerology, title: str, path,
              zoom_prb: int = 0, zoom_num_prbs: int = 2, summary_lines=None):
    """Left: the whole carrier. Middle: a few PRBs at RE resolution. Right: the numbers."""
    fig = plt.figure(figsize=(16, 7.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 0.9], wspace=0.28)

    ax = fig.add_subplot(gs[0])
    _draw(ax, grid)
    n_prb = grid.shape[0] // SUBCARRIERS_PER_PRB
    step = max(1, n_prb // 10)
    ax.set_yticks(np.arange(0, n_prb, step) * SUBCARRIERS_PER_PRB)
    ax.set_yticklabels(np.arange(0, n_prb, step))
    ax.set_ylabel("PRB (12 subcarriers each)")
    ax.set_title(f"Whole carrier: {n_prb} PRBs")
    r0 = zoom_prb * SUBCARRIERS_PER_PRB
    r1 = r0 + zoom_num_prbs * SUBCARRIERS_PER_PRB
    ax.add_patch(plt.Rectangle((-0.5, r0 - 0.5), SYMBOLS_PER_SLOT, r1 - r0,
                               fill=False, edgecolor="black", linewidth=2))

    ax = fig.add_subplot(gs[1])
    _draw(ax, grid[r0:r1], row_start=r0, re_lines=True)
    ax.set_yticks(range(r0, r1, 2))
    ax.set_ylabel("Subcarrier")
    ax.set_title(f"Zoom: PRB {zoom_prb}-{zoom_prb + zoom_num_prbs - 1}, every resource element")

    ax = fig.add_subplot(gs[2])
    ax.axis("off")
    present = [re for re in RE if np.any(grid == re)]
    ax.legend(handles=[Patch(facecolor=STYLE[re][0], edgecolor="#555555", label=STYLE[re][1]) for re in present],
              loc="upper left", frameon=False, fontsize=10)
    info = [f"Numerology mu = {num.mu}: {num.scs_khz} kHz SCS",
            f"Slot = {num.slot_duration_s * 1e3:g} ms, {num.slots_per_subframe} slot(s) per ms",
            f"Symbol = {num.symbol_durations_s()[1] * 1e6:.2f} us (CP {num.normal_cp_s * 1e6:.2f} us)",
            ""] + (summary_lines or [])
    ax.text(0.0, 0.42, "\n".join(info), va="top", family="monospace", fontsize=9.5, transform=ax.transAxes)

    fig.suptitle(title, fontsize=14)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_numerologies(path):
    """One 1 ms subframe cut into slots for mu = 0..3: same 14 symbols, shorter and shorter."""
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for row, mu in enumerate(range(4)):
        num = Numerology(mu)
        for s in range(num.slots_per_subframe):
            start = s * num.slot_duration_s * 1e3
            ax.broken_barh([(start, num.slot_duration_s * 1e3)], (row - 0.38, 0.76),
                           facecolors="#56B4E9" if s % 2 == 0 else "#0072B2", edgecolor="white")
        ax.text(1.01, row, f"{num.slot_duration_s * 1e3:g} ms/slot, symbol {num.useful_symbol_s * 1e6:.1f} us",
                va="center", fontsize=9, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(4))
    ax.set_yticklabels([f"mu={m}  ({15 * 2 ** m} kHz)" for m in range(4)])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Time within one 1 ms subframe (ms)")
    ax.set_title("NR numerologies: each slot is 14 OFDM symbols; higher SCS means shorter slots")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)

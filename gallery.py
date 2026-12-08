"""Render all the example figures and tables in results/.

    python gallery.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from nrgrid.grid import RE, CoresetConfig, PdschConfig, SlotConfig, SsbConfig, build_slot
from nrgrid.numerology import Numerology, max_prbs
from nrgrid.plot import STYLE, _draw, plot_numerologies, plot_slot
from nrgrid.summary import summarize

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)


def typical_slot():
    """A 20 MHz, 30 kHz carrier with control, data and a sync block."""
    num = Numerology(1)
    cfg = SlotConfig(num_prbs=max_prbs(20, 30), ssb=SsbConfig(start_prb=10, pci=1))
    grid = build_slot(cfg)
    lines = summarize(grid, num).lines()
    plot_slot(grid, num, "Typical NR downlink slot: 20 MHz, 30 kHz SCS, CORESET + PDSCH + SSB",
              OUT / "1_typical_slot.png", zoom_prb=0, summary_lines=lines)
    plot_slot(grid, num, "Same slot, zoomed into the SS/PBCH block (PCI = 1, so PBCH DMRS shift v = 1)",
              OUT / "2_ssb_zoom.png", zoom_prb=14, summary_lines=lines)
    print("saved 1_typical_slot.png, 2_ssb_zoom.png")


def compare_panels(filename, title, configs):
    """Side-by-side zooms of one PRB, one panel per config: [(label, PdschConfig)]."""
    fig, axes = plt.subplots(1, len(configs), figsize=(4.2 * len(configs), 5.2), sharey=True)
    present = set()
    for ax, (label, pdsch) in zip(axes, configs):
        grid = build_slot(SlotConfig(num_prbs=4, coreset=None, pdsch=pdsch))  # PDSCH only, to isolate DMRS
        _draw(ax, grid[:12], re_lines=True)
        s = summarize(grid, Numerology(1))
        ax.set_title(f"{label}\nDMRS overhead {100 * s.dmrs_overhead:.1f} %", fontsize=10.5)
        ax.set_yticks(range(0, 12))
        present |= {re for re in RE if (grid == re).any()}
    axes[0].set_ylabel("Subcarrier (one PRB)")
    fig.legend(handles=[Patch(facecolor=STYLE[re][0], edgecolor="#555555", label=STYLE[re][1])
                        for re in RE if re in present],
               loc="lower center", ncol=len(present), frameon=False)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / filename, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {filename}")


def dmrs_time_positions():
    """More DMRS symbols = better tracking of a moving channel, less room for data."""
    compare_panels("3_dmrs_additional_positions.png",
                   "dmrs-AdditionalPosition: pilots in time (PDSCH symbols 2-13, type A, l0 = 2)",
                   [(f"pos{p}", PdschConfig(dmrs_additional_position=p)) for p in range(4)])


def dmrs_frequency_patterns():
    """Type 1 comb vs type 2 pairs, and leaving room for other users' pilots."""
    compare_panels("4_dmrs_types.png",
                   "DMRS in frequency: configuration type and CDM groups without data (pos1)",
                   [("Type 1, 1 CDM group w/o data", PdschConfig(dmrs_additional_position=1)),
                    ("Type 1, 2 CDM groups w/o data", PdschConfig(dmrs_additional_position=1, cdm_groups_without_data=2)),
                    ("Type 2, 1 CDM group w/o data", PdschConfig(dmrs_additional_position=1, dmrs_config_type=2)),
                    ("Type 2, 3 CDM groups w/o data", PdschConfig(dmrs_additional_position=1, dmrs_config_type=2,
                                                                  cdm_groups_without_data=3))])


def rate_table():
    """How bandwidth, SCS and DMRS choices move the rough data rate."""
    rows = []
    for bw, scs in [(20, 15), (20, 30), (50, 30), (100, 30), (100, 60)]:
        num = Numerology({15: 0, 30: 1, 60: 2}[scs])
        n = max_prbs(bw, scs)
        for pos in (1, 2):
            grid = build_slot(SlotConfig(num_prbs=n, coreset=CoresetConfig(num_prbs=24, duration=2),
                                         pdsch=PdschConfig(dmrs_additional_position=pos)))
            s = summarize(grid, num, qm=8, code_rate=0.93, layers=4)
            rows.append(f"| {bw} MHz | {scs} kHz | {n} | pos{pos} | {s.pdsch_data} | "
                        f"{num.slot_duration_s * 1e3:g} ms | {s.rate_bps / 1e6:,.0f} |")
    text = ["# Rough peak downlink rate",
            "",
            "256-QAM (Qm = 8), code rate 0.93, 4 MIMO layers, 2-symbol CORESET of 24 PRBs in every slot,",
            "PDSCH symbols 2-13, DMRS type 1. No CSI-RS/TRS/SSB, all slots downlink: an upper estimate.",
            "",
            "| Bandwidth | SCS | PRBs | DMRS | Data REs per slot | Slot | Rate (Mbit/s) |",
            "|---|---|---|---|---|---|---|"] + rows
    (OUT / "rates.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("saved rates.md")


if __name__ == "__main__":
    plot_numerologies(OUT / "0_numerologies.png")
    print("saved 0_numerologies.png")
    typical_slot()
    dmrs_time_positions()
    dmrs_frequency_patterns()
    rate_table()

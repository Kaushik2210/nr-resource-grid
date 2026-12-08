"""Command line: draw one slot.

    python -m nrgrid --mu 1 --bw 20 --ssb 10 --out slot.png
    python -m nrgrid --help
"""

import argparse

from .grid import CoresetConfig, PdschConfig, SlotConfig, SsbConfig, build_slot
from .numerology import Numerology, max_prbs
from .plot import plot_slot
from .summary import summarize


def main(argv=None):
    p = argparse.ArgumentParser(description="Draw a 5G NR downlink slot's resource grid.")
    p.add_argument("--mu", type=int, default=1, help="numerology 0..2 for FR1 (default 1 = 30 kHz)")
    p.add_argument("--bw", type=int, default=20, help="channel bandwidth in MHz (default 20)")
    p.add_argument("--prbs", type=int, help="override the PRB count instead of using --bw")
    p.add_argument("--coreset-prbs", type=int, default=24)
    p.add_argument("--coreset-symbols", type=int, default=2)
    p.add_argument("--start", type=int, default=2, help="PDSCH start symbol S (0..3)")
    p.add_argument("--length", type=int, default=12, help="PDSCH length L in symbols")
    p.add_argument("--l0", type=int, default=2, help="dmrs-TypeA-Position: 2 or 3")
    p.add_argument("--add-pos", type=int, default=2, help="dmrs-AdditionalPosition 0..3")
    p.add_argument("--dmrs-type", type=int, default=1, help="DMRS configuration type 1 or 2")
    p.add_argument("--cdm-no-data", type=int, default=1, help="CDM groups without data")
    p.add_argument("--ssb", type=int, help="put an SSB starting at this PRB")
    p.add_argument("--pci", type=int, default=0, help="physical cell ID (PBCH DMRS shift)")
    p.add_argument("--qm", type=int, default=6, help="bits per RE: 2 QPSK, 4 16QAM, 6 64QAM, 8 256QAM")
    p.add_argument("--rate", type=float, default=0.75, help="code rate")
    p.add_argument("--layers", type=int, default=1, help="MIMO layers")
    p.add_argument("--zoom", type=int, default=0, help="first PRB of the zoomed view")
    p.add_argument("--out", default="slot.png")
    a = p.parse_args(argv)

    num = Numerology(a.mu)
    n_prb = a.prbs or max_prbs(a.bw, num.scs_khz)
    cfg = SlotConfig(
        num_prbs=n_prb,
        coreset=CoresetConfig(num_prbs=a.coreset_prbs, duration=a.coreset_symbols) if a.coreset_symbols else None,
        pdsch=PdschConfig(start_symbol=a.start, num_symbols=a.length, dmrs_type_a_position=a.l0,
                          dmrs_additional_position=a.add_pos, dmrs_config_type=a.dmrs_type,
                          cdm_groups_without_data=a.cdm_no_data),
        ssb=SsbConfig(start_prb=a.ssb, pci=a.pci) if a.ssb is not None else None,
    )
    grid = build_slot(cfg)
    summary = summarize(grid, num, qm=a.qm, code_rate=a.rate, layers=a.layers)
    title = f"NR downlink slot: {a.bw if not a.prbs else '-'} MHz, {num.scs_khz} kHz SCS"
    plot_slot(grid, num, title, a.out, zoom_prb=a.zoom, summary_lines=summary.lines())
    print("\n".join(summary.lines()))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()

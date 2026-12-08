"""Numbers behind the picture: how many REs do what, overhead, and a
rough data rate.

    rate ~= data REs x bits per RE (Qm) x code rate (R) x layers / slot duration

This is the same idea as the 3GPP peak-rate formula (TS 38.306 §4.1.2),
but counted from an actual slot instead of a fixed overhead factor. It
still leaves out things a real network adds (CSI-RS, TRS, PTRS, PDCCH
only in some slots), so treat it as an upper estimate.
"""

from dataclasses import dataclass

import numpy as np

from .grid import RE
from .numerology import Numerology


LABELS = {
    "EMPTY": "Unused", "PDCCH": "PDCCH", "PDCCH_DMRS": "PDCCH DMRS", "PDSCH": "PDSCH data",
    "PDSCH_DMRS": "PDSCH DMRS", "DMRS_RESERVED": "DMRS reserved", "PSS": "PSS", "SSS": "SSS",
    "PBCH": "PBCH", "PBCH_DMRS": "PBCH DMRS", "SSB_ZERO": "SSB zero",
}


@dataclass
class SlotSummary:
    counts: dict[str, int]
    total_res: int
    pdsch_allocated: int     # REs inside the PDSCH allocation (data + DMRS + reserved + collisions)
    pdsch_data: int
    dmrs_overhead: float     # share of the PDSCH allocation spent on DMRS
    rate_bps: float

    def lines(self) -> list[str]:
        out = [f"{LABELS[name]:<16}{n:>7}  ({100 * n / self.total_res:5.1f} %)"
               for name, n in self.counts.items() if n]
        out += [
            "",
            f"PDSCH data REs : {self.pdsch_data}",
            f"DMRS overhead  : {100 * self.dmrs_overhead:.1f} % of the PDSCH allocation",
            f"Rough data rate: {self.rate_bps / 1e6:.1f} Mbit/s",
        ]
        return out


def summarize(grid: np.ndarray, num: Numerology, pdsch_mask: np.ndarray | None = None,
              qm: int = 6, code_rate: float = 0.75, layers: int = 1) -> SlotSummary:
    """`pdsch_mask` marks the REs of the PDSCH allocation (to compute overhead).
    Defaults: 64-QAM (Qm = 6), rate 3/4, one layer."""
    counts = {re.name: int(np.count_nonzero(grid == re)) for re in RE}
    data = counts["PDSCH"]
    if pdsch_mask is None:
        pdsch_mask = np.isin(grid, [RE.PDSCH, RE.PDSCH_DMRS, RE.DMRS_RESERVED])
    allocated = int(pdsch_mask.sum())
    dmrs = int(np.count_nonzero(np.isin(grid[pdsch_mask], [RE.PDSCH_DMRS, RE.DMRS_RESERVED])))
    rate = data * qm * code_rate * layers / num.slot_duration_s
    return SlotSummary(counts, grid.size, allocated, data, dmrs / allocated if allocated else 0.0, rate)

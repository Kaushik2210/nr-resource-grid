"""Build the resource grid of one downlink NR slot.

The grid is subcarriers (frequency, rows) x 14 OFDM symbols (time,
columns). Every cell is a resource element (RE): one subcarrier for one
symbol, carrying one QAM symbol. This is exactly the `grid` array from
the OFDM project, but now each RE has a job assigned by 3GPP rules.

What we place (all from TS 38.211):
  * CORESET / PDCCH (§7.3.2, §7.4.1.3): the control region at the start
    of the slot, where the gNB tells UEs "you have data in these RBs".
    Its DMRS sits on subcarriers 1, 5, 9 of every RB.
  * PDSCH (§7.3.1): the data channel. Mapping type A: starts in symbol
    S (0..3), lasts L symbols, counted from the start of the slot.
  * PDSCH DMRS (§7.4.1.1): pilots for channel estimation, i.e. the
    pilots from the OFDM project. First one at symbol 2 or 3, optional
    extra ones later in the slot to track Doppler.
  * SS/PBCH block (§7.4.3): the beacon a phone finds first: sync signals
    (PSS, SSS) plus the broadcast channel (PBCH) and its DMRS.

When channels overlap, the higher-priority one wins:
SSB > PDCCH > DMRS > PDSCH data. (A real gNB rate-matches the PDSCH
around them; the effect on the picture is the same.)
"""

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from .numerology import SUBCARRIERS_PER_PRB, SYMBOLS_PER_SLOT


class RE(IntEnum):
    """What a resource element is used for."""
    EMPTY = 0
    PDCCH = 1
    PDCCH_DMRS = 2
    PDSCH = 3
    PDSCH_DMRS = 4
    DMRS_RESERVED = 5   # DMRS positions left empty for other CDM groups (no data)
    PSS = 6
    SSS = 7
    PBCH = 8
    PBCH_DMRS = 9
    SSB_ZERO = 10       # inside the SSB but transmitted as zero


# TS 38.211 Table 7.4.1.1.2-3: PDSCH mapping type A, single-symbol DMRS.
# Extra DMRS symbols (beyond l0) for each duration l_d, per
# dmrs-AdditionalPosition = pos0, pos1, pos2, pos3.
# l_d = number of symbols from the start of the slot to the end of the PDSCH.
_TYPE_A_ADDITIONAL = {
    **{ld: ([], [], [], []) for ld in range(3, 8)},
    8: ([], [7], [7], [7]),
    9: ([], [7], [7], [7]),
    10: ([], [9], [6, 9], [6, 9]),
    11: ([], [9], [6, 9], [6, 9]),
    12: ([], [9], [6, 9], [5, 8, 11]),
    13: ([], [11], [7, 11], [5, 8, 11]),
    14: ([], [11], [7, 11], [5, 8, 11]),
}


def dmrs_symbols_type_a(ld: int, l0: int, additional_position: int) -> list[int]:
    """Which OFDM symbols carry PDSCH DMRS (mapping type A, single-symbol DMRS).

    l0 is dmrs-TypeA-Position (2 or 3). More additional positions = more
    pilots in time = better tracking of a fast-changing channel, but
    fewer REs for data.
    """
    if l0 not in (2, 3):
        raise ValueError("dmrs-TypeA-Position (l0) must be 2 or 3")
    if additional_position == 3 and l0 != 2:
        raise ValueError("pos3 is only allowed with dmrs-TypeA-Position = 2")
    if ld not in _TYPE_A_ADDITIONAL:
        raise ValueError("type A PDSCH must end between symbol 3 and 14 (l_d in 3..14)")
    return [l0] + _TYPE_A_ADDITIONAL[ld][additional_position]


def dmrs_cdm_group_mask(num_subcarriers: int, config_type: int, group: int) -> np.ndarray:
    """Subcarriers used by one DMRS CDM group (TS 38.211 §7.4.1.1.2).

    Type 1: k = 4n + 2k' + delta -> a comb: group 0 on even subcarriers,
            group 1 on odd ones. 2 groups.
    Type 2: k = 6n + k' + delta, delta in {0, 2, 4} -> pairs of adjacent
            subcarriers: group 0 on {0,1, 6,7}, group 1 on {2,3, 8,9},
            group 2 on {4,5, 10,11} of every RB. 3 groups, more ports.
    """
    k = np.arange(num_subcarriers)
    if config_type == 1:
        if group not in (0, 1):
            raise ValueError("DMRS type 1 has CDM groups 0 and 1")
        return k % 2 == group
    if config_type == 2:
        if group not in (0, 1, 2):
            raise ValueError("DMRS type 2 has CDM groups 0, 1 and 2")
        return (k % 6) // 2 == group
    raise ValueError("DMRS configuration type must be 1 or 2")


@dataclass
class CoresetConfig:
    start_prb: int = 0
    num_prbs: int = 24      # must be a multiple of 6 (one CCE = 6 REGs = 6 RBs x 1 symbol)
    duration: int = 2       # 1..3 symbols


@dataclass
class PdschConfig:
    start_prb: int = 0
    num_prbs: int | None = None       # None = the whole carrier
    start_symbol: int = 2             # S
    num_symbols: int = 12             # L
    dmrs_type_a_position: int = 2     # l0
    dmrs_additional_position: int = 2 # pos0..pos3 (pos2 is the default when not configured)
    dmrs_config_type: int = 1
    cdm_groups_without_data: int = 1  # 1: other comb half carries data; 2 (or 3): left empty


@dataclass
class SsbConfig:
    start_prb: int = 0       # SSB is 20 PRBs (240 subcarriers) wide
    first_symbol: int = 2    # e.g. case A/C: first SSB of the slot starts at symbol 2
    pci: int = 0             # physical cell ID, sets the PBCH DMRS shift v = PCI mod 4


@dataclass
class SlotConfig:
    num_prbs: int = 51
    coreset: CoresetConfig | None = field(default_factory=CoresetConfig)
    pdsch: PdschConfig | None = field(default_factory=PdschConfig)
    ssb: SsbConfig | None = None


def _place(grid: np.ndarray, rows, cols, value: RE, protected: np.ndarray):
    """Write `value` into grid[rows, cols] wherever no higher-priority RE sits yet."""
    sub = grid[np.ix_(rows, cols)]
    free = ~protected[np.ix_(rows, cols)]
    sub[free] = value
    grid[np.ix_(rows, cols)] = sub
    prot = protected[np.ix_(rows, cols)]
    prot[free] = True
    protected[np.ix_(rows, cols)] = prot


def _ssb(grid, protected, cfg: SsbConfig):
    """SS/PBCH block, TS 38.211 Table 7.4.3.1-1. 4 symbols x 240 subcarriers:
        symbol 0: PSS on subcarriers 56..182 (127 of them), rest zero
        symbol 1: PBCH on all 240
        symbol 2: SSS on 56..182, PBCH on 0..47 and 192..239, zero between
        symbol 3: PBCH on all 240
    PBCH DMRS takes every 4th PBCH subcarrier, shifted by v = PCI mod 4.
    """
    k0 = cfg.start_prb * SUBCARRIERS_PER_PRB
    if k0 + 240 > grid.shape[0] or cfg.first_symbol + 4 > SYMBOLS_PER_SLOT:
        raise ValueError("SSB does not fit in the slot")
    block = np.full((240, 4), RE.SSB_ZERO)
    k = np.arange(240)
    sync = (k >= 56) & (k <= 182)
    block[sync, 0] = RE.PSS
    block[sync, 2] = RE.SSS
    block[:, 1] = RE.PBCH
    block[:, 3] = RE.PBCH
    block[(k <= 47) | (k >= 192), 2] = RE.PBCH
    v = cfg.pci % 4
    pbch_dmrs_rows = (k % 4) == v
    for col in (1, 2, 3):
        hit = pbch_dmrs_rows & (block[:, col] == RE.PBCH)
        block[hit, col] = RE.PBCH_DMRS
    grid[k0:k0 + 240, cfg.first_symbol:cfg.first_symbol + 4] = block
    protected[k0:k0 + 240, cfg.first_symbol:cfg.first_symbol + 4] = True


def _coreset(grid, protected, cfg: CoresetConfig, num_sc: int):
    if cfg.num_prbs % 6:
        raise ValueError("CORESET size must be a multiple of 6 PRBs")
    if cfg.duration not in (1, 2, 3):
        raise ValueError("CORESET duration must be 1, 2 or 3 symbols")
    rows = np.arange(cfg.start_prb * 12, (cfg.start_prb + cfg.num_prbs) * 12)
    if rows[-1] >= num_sc:
        raise ValueError("CORESET does not fit in the carrier")
    cols = np.arange(cfg.duration)
    dmrs_rows = rows[rows % 12 % 4 == 1]   # k = 12n + 4k' + 1 -> subcarriers 1, 5, 9
    _place(grid, dmrs_rows, cols, RE.PDCCH_DMRS, protected)
    _place(grid, rows, cols, RE.PDCCH, protected)


def _pdsch(grid, protected, cfg: PdschConfig, num_sc: int, num_prbs_carrier: int):
    n_prb = cfg.num_prbs if cfg.num_prbs is not None else num_prbs_carrier - cfg.start_prb
    rows = np.arange(cfg.start_prb * 12, (cfg.start_prb + n_prb) * 12)
    if rows.size == 0 or rows[-1] >= num_sc:
        raise ValueError("PDSCH does not fit in the carrier")
    if cfg.start_symbol not in range(4):
        raise ValueError("mapping type A: PDSCH start symbol S must be 0..3")
    end = cfg.start_symbol + cfg.num_symbols
    if end > SYMBOLS_PER_SLOT:
        raise ValueError("PDSCH runs past the end of the slot")
    dmrs_syms = dmrs_symbols_type_a(end, cfg.dmrs_type_a_position, cfg.dmrs_additional_position)
    if cfg.start_symbol > dmrs_syms[0]:
        raise ValueError("the first DMRS symbol must be inside the PDSCH")
    max_groups = 2 if cfg.dmrs_config_type == 1 else 3
    if not 1 <= cfg.cdm_groups_without_data <= max_groups:
        raise ValueError(f"cdm_groups_without_data must be 1..{max_groups} for this DMRS type")

    local = np.arange(rows.size)  # DMRS patterns are defined relative to the subcarrier grid
    pilot_rows = rows[dmrs_cdm_group_mask(rows.size, cfg.dmrs_config_type, 0)[local]]
    reserved = np.zeros(rows.size, dtype=bool)
    for g in range(1, cfg.cdm_groups_without_data):
        reserved |= dmrs_cdm_group_mask(rows.size, cfg.dmrs_config_type, g)
    reserved_rows = rows[reserved]
    dmrs_cols = np.array(dmrs_syms)
    _place(grid, pilot_rows, dmrs_cols, RE.PDSCH_DMRS, protected)
    if reserved_rows.size:
        _place(grid, reserved_rows, dmrs_cols, RE.DMRS_RESERVED, protected)
    _place(grid, rows, np.arange(cfg.start_symbol, end), RE.PDSCH, protected)


def build_slot(cfg: SlotConfig) -> np.ndarray:
    """Return an int array (num_subcarriers, 14) of RE codes."""
    num_sc = cfg.num_prbs * SUBCARRIERS_PER_PRB
    grid = np.full((num_sc, SYMBOLS_PER_SLOT), RE.EMPTY, dtype=np.int8)
    protected = np.zeros(grid.shape, dtype=bool)
    # Highest priority first: whoever is placed first keeps the RE.
    if cfg.ssb:
        _ssb(grid, protected, cfg.ssb)
    if cfg.coreset:
        _coreset(grid, protected, cfg.coreset, num_sc)
    if cfg.pdsch:
        _pdsch(grid, protected, cfg.pdsch, num_sc, cfg.num_prbs)
    return grid

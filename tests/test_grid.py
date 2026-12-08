"""Checks against TS 38.211 / 38.101-1 rules."""

import numpy as np
import pytest

from nrgrid.grid import (RE, CoresetConfig, PdschConfig, SlotConfig, SsbConfig, build_slot,
                         dmrs_cdm_group_mask, dmrs_symbols_type_a)
from nrgrid.numerology import Numerology, max_prbs
from nrgrid.summary import summarize


# --- numerology -------------------------------------------------------------
@pytest.mark.parametrize("mu, scs, slot_ms", [(0, 15, 1.0), (1, 30, 0.5), (2, 60, 0.25), (3, 120, 0.125)])
def test_numerology_basics(mu, scs, slot_ms):
    num = Numerology(mu)
    assert num.scs_khz == scs
    assert num.slot_duration_s == pytest.approx(slot_ms * 1e-3)
    assert num.useful_symbol_s == pytest.approx(1 / (scs * 1e3))


@pytest.mark.parametrize("mu", [0, 1, 2, 3])
def test_symbols_fill_the_half_subframe_exactly(mu):
    """With the longer first symbol, every 0.5 ms adds up exactly."""
    num = Numerology(mu)
    slots_per_half = max(1, num.slots_per_subframe // 2)
    total = sum(sum(num.symbol_durations_s(s)) for s in range(slots_per_half))
    assert total == pytest.approx(0.5e-3 * max(1, 2 // num.slots_per_subframe), rel=1e-12)


def test_normal_cp_at_15khz():
    assert Numerology(0).normal_cp_s == pytest.approx(4.6875e-6)


def test_bandwidth_table():
    assert max_prbs(100, 30) == 273
    assert max_prbs(20, 15) == 106
    assert max_prbs(20, 30) == 51
    with pytest.raises(ValueError):
        max_prbs(100, 15)  # 100 MHz isn't allowed at 15 kHz in FR1


# --- DMRS -------------------------------------------------------------------
@pytest.mark.parametrize("ld, l0, pos, expected", [
    (14, 2, 0, [2]),
    (14, 2, 1, [2, 11]),
    (14, 2, 2, [2, 7, 11]),
    (14, 2, 3, [2, 5, 8, 11]),
    (12, 3, 2, [3, 6, 9]),
    (9, 2, 1, [2, 7]),
    (7, 2, 3, [2]),
])
def test_dmrs_symbol_table(ld, l0, pos, expected):
    assert dmrs_symbols_type_a(ld, l0, pos) == expected


def test_pos3_needs_l0_equal_2():
    with pytest.raises(ValueError):
        dmrs_symbols_type_a(14, 3, 3)


def test_dmrs_type1_is_a_comb():
    assert np.flatnonzero(dmrs_cdm_group_mask(12, 1, 0)).tolist() == [0, 2, 4, 6, 8, 10]
    assert np.flatnonzero(dmrs_cdm_group_mask(12, 1, 1)).tolist() == [1, 3, 5, 7, 9, 11]


def test_dmrs_type2_uses_adjacent_pairs():
    assert np.flatnonzero(dmrs_cdm_group_mask(12, 2, 0)).tolist() == [0, 1, 6, 7]
    assert np.flatnonzero(dmrs_cdm_group_mask(12, 2, 2)).tolist() == [4, 5, 10, 11]


def test_cdm_groups_without_data_empties_the_other_comb():
    grid = build_slot(SlotConfig(num_prbs=10, coreset=None,
                                 pdsch=PdschConfig(cdm_groups_without_data=2)))
    dmrs_symbol = grid[:, 2]
    assert np.all(dmrs_symbol[0::2] == RE.PDSCH_DMRS)
    assert np.all(dmrs_symbol[1::2] == RE.DMRS_RESERVED)
    assert not np.any(dmrs_symbol == RE.PDSCH)


# --- CORESET ----------------------------------------------------------------
def test_pdcch_dmrs_on_subcarriers_1_5_9():
    grid = build_slot(SlotConfig(num_prbs=12, coreset=CoresetConfig(num_prbs=6, duration=3), pdsch=None))
    for sym in range(3):
        rows = np.flatnonzero(grid[:, sym] == RE.PDCCH_DMRS)
        assert rows.size == 6 * 3
        assert set(rows % 12) == {1, 5, 9}
    assert np.all(grid[:, 3:] == RE.EMPTY)


def test_coreset_size_must_be_multiple_of_6():
    with pytest.raises(ValueError):
        build_slot(SlotConfig(num_prbs=20, coreset=CoresetConfig(num_prbs=10)))


# --- SSB --------------------------------------------------------------------
def test_ssb_structure():
    grid = build_slot(SlotConfig(num_prbs=30, coreset=None, pdsch=None, ssb=SsbConfig(start_prb=5, pci=3)))
    assert np.count_nonzero(grid == RE.PSS) == 127
    assert np.count_nonzero(grid == RE.SSS) == 127
    pbch = np.isin(grid, [RE.PBCH, RE.PBCH_DMRS])
    assert np.count_nonzero(pbch) == 240 + 240 + 48 + 48   # symbols 1 and 3 full, symbol 2 edges
    dmrs_rows = np.flatnonzero((grid == RE.PBCH_DMRS).any(axis=1)) - 5 * 12
    assert set(dmrs_rows % 4) == {3}                        # v = PCI mod 4
    assert np.count_nonzero(grid == RE.PBCH_DMRS) == np.count_nonzero(pbch) // 4


def test_ssb_beats_pdsch_where_they_overlap():
    grid = build_slot(SlotConfig(num_prbs=51, ssb=SsbConfig(start_prb=10)))
    ssb_area = grid[120:360, 2:6]
    assert not np.any(np.isin(ssb_area, [RE.PDSCH, RE.PDSCH_DMRS]))


# --- whole slot -------------------------------------------------------------
def test_every_re_is_accounted_for():
    grid = build_slot(SlotConfig(num_prbs=51, ssb=SsbConfig(start_prb=10)))
    s = summarize(grid, Numerology(1))
    assert sum(s.counts.values()) == 51 * 12 * 14


def test_dmrs_overhead_matches_hand_count():
    """Type 1, one CDM group, 3 DMRS symbols out of 12 PDSCH symbols:
    half of each DMRS symbol is pilot -> 1.5 / 12 = 12.5 %."""
    grid = build_slot(SlotConfig(num_prbs=20, coreset=None, pdsch=PdschConfig()))
    assert summarize(grid, Numerology(1)).dmrs_overhead == pytest.approx(0.125)


def test_rate_formula():
    grid = build_slot(SlotConfig(num_prbs=20, coreset=None, pdsch=PdschConfig()))
    s = summarize(grid, Numerology(1), qm=4, code_rate=0.5, layers=2)
    assert s.rate_bps == pytest.approx(s.pdsch_data * 4 * 0.5 * 2 / 0.5e-3)


def test_pdsch_must_contain_first_dmrs():
    with pytest.raises(ValueError):
        build_slot(SlotConfig(num_prbs=10, pdsch=PdschConfig(start_symbol=3, num_symbols=10,
                                                             dmrs_type_a_position=2)))

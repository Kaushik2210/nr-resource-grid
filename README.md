# NR resource grid visualizer

Draws what every resource element (one subcarrier × one OFDM symbol) of a 5G NR downlink slot is used for: control (PDCCH), data (PDSCH), pilots (DMRS) and the sync block (SSB). The placement follows the rules in 3GPP TS 38.211, and it reports overhead and a rough data rate.

This is Phase 1 of my NVIDIA AI Aerial / 6G learning roadmap. In [Phase 0](https://github.com/Kaushik2210/ofdm-from-scratch) I built an OFDM link, where the pilots were "every 4th subcarrier". Here are the real 5G rules for where pilots go, and why. These are the same structures cuPHY processes on the GPU (Phase 3).

![Typical slot](results/1_typical_slot.png)

## Run it

```bash
pip install -r requirements.txt
python -m pytest                              # 29 tests against 38.211 / 38.101-1 rules
python gallery.py                             # all figures + rate table → results/
python -m nrgrid --mu 1 --bw 20 --ssb 10      # your own slot → slot.png
python -m nrgrid --help                       # every option
```

Examples:
```bash
python -m nrgrid --mu 0 --bw 10 --add-pos 3 --out slot_15khz.png           # 15 kHz, 4 DMRS symbols
python -m nrgrid --mu 1 --bw 100 --dmrs-type 2 --cdm-no-data 3 --zoom 50   # 100 MHz, DMRS type 2
python -m nrgrid --mu 1 --bw 20 --qm 8 --rate 0.93 --layers 4              # rate for 256-QAM, 4 layers
```

## Code map

| File | What it does | Spec |
|---|---|---|
| `nrgrid/numerology.py` | SCS, slot length, symbol and CP timing, bandwidth → PRB table | 38.211 §4, 38.101-1 Table 5.3.2-1 |
| `nrgrid/grid.py` | Places SSB, CORESET/PDCCH, PDSCH and its DMRS on the grid | 38.211 §7.3, §7.4 |
| `nrgrid/summary.py` | Counts REs, DMRS overhead, rough data rate | Same idea as 38.306 §4.1.2 |
| `nrgrid/plot.py` | Whole-carrier view, RE-level zoom, legend and numbers | Okabe-Ito colours (colour-blind safe) |
| `nrgrid/__main__.py` | Command-line interface | |

## What the figures teach

### Numerology: one design, many speeds
![Numerologies](results/0_numerologies.png)

Every slot is 14 symbols, whatever the subcarrier spacing. Doubling the SCS halves the symbol, so slots get shorter: 1 ms at 15 kHz, 0.125 ms at 120 kHz. Short slots mean low latency and tolerance to Doppler. Long symbols mean a long CP that tolerates long echoes (see experiment 3 of the OFDM project). The CP is a fixed 7 % of the symbol, and the first symbol of every 0.5 ms gets a tiny bit extra so half-subframes line up exactly (a test checks this).

### A whole slot (figure at the top)
20 MHz at 30 kHz = 51 PRBs = 612 subcarriers, slot = 0.5 ms.
- **CORESET** (orange, symbols 0–1): where the PDCCH tells each phone "your data is in these RBs, with this modulation". Its DMRS is fixed on subcarriers 1, 5 and 9 of every RB.
- **PDSCH** (light blue): the user data, symbols 2–13.
- **DMRS** (dark blue): pilots for channel estimation. These are the pilots from the OFDM project, placed by a table instead of by hand.
- **SSB** (green/yellow/pink): the beacon a phone looks for when it powers on. It's always 240 subcarriers × 4 symbols, and the data has to make room for it.

### Inside the SS/PBCH block
![SSB zoom](results/2_ssb_zoom.png)

PSS and SSS (127 subcarriers each, in the middle of the block) give the phone timing and the cell ID. The PBCH carries the master information block. Its DMRS sits on every 4th subcarrier, shifted by `PCI mod 4`, so neighbouring cells' pilots usually don't collide.

### DMRS in time: tracking a moving channel
![DMRS additional positions](results/3_dmrs_additional_positions.png)

`dmrs-AdditionalPosition` adds pilot symbols later in the slot: overhead goes 4.2 → 8.3 → 12.5 → 16.7 %. This is experiment 9 of the OFDM project, standardised. A fast-moving user needs pilots spread in time, while a stationary user wastes them. Positions come from 38.211 Table 7.4.1.1.2-3 (mapping type A).

### DMRS in frequency: room for more users
![DMRS types](results/4_dmrs_types.png)

- **Type 1:** a comb on every other subcarrier, 2 CDM groups, 4 antenna ports (8 with double-symbol DMRS).
- **Type 2:** pairs of adjacent subcarriers, 3 CDM groups, 6 ports (12 with double-symbol DMRS), for more MIMO users at once.
- **CDM groups without data:** in multi-user MIMO, *other* users' pilots occupy the other groups, so those REs must stay empty (grey). Overhead jumps from 8.3 % to 16.7 %. That's the price of pairing users.

### What does it add up to?
[results/rates.md](results/rates.md) counts data REs in real slots. At 100 MHz and 30 kHz with 256-QAM, rate 0.93 and 4 layers, the estimate is **about 2.1 Gbit/s**. That's a little under the ~2.3 Gbit/s the 3GPP peak formula gives, because a CORESET is counted in every slot. Also:
- 20 MHz at 15 kHz and at 30 kHz give almost the same rate. The numerology changes *latency*, not capacity.
- Going from pos1 to pos2 DMRS costs about 5 % of throughput.

## Simplifications (on purpose)
- Downlink only; PDSCH mapping type A with single-symbol DMRS.
- One slot at a time: no TDD uplink/downlink pattern, no SSB burst pattern across slots.
- The SSB uses the same SCS as the carrier, at a PRB-aligned position.
- The CORESET is filled entirely with PDCCH (a real CORESET is only partly used, and PDSCH can reuse the rest).
- No CSI-RS, TRS or PTRS.

## Exercises / next steps
1. **Double-symbol DMRS** (`maxLength = len2`): DMRS on two adjacent symbols. Add it to `dmrs_symbols_type_a` (38.211 Table 7.4.1.1.2-4).
2. **PDSCH mapping type B** ("mini-slots", 2/4/7 symbols starting anywhere) for low-latency traffic. DMRS is relative to the PDSCH start instead of the slot.
3. **PUSCH (uplink):** same idea, different table (38.211 Table 6.4.1.1.3-3), plus DFT-s-OFDM.
4. **CSI-RS:** add a 1-port CSI-RS for channel quality measurement and watch it take REs from the PDSCH.
5. **A whole frame:** draw 10 ms with a TDD pattern (e.g. DDDSU) and the SSB burst (case C: symbols 2 and 8 of the first slots).
6. **Connect to Phase 0:** feed `build_slot`'s DMRS positions into the OFDM simulator as the pilot pattern, and compare BER for pos0 vs pos2 under Doppler.

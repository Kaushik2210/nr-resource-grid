"""5G NR numerology: subcarrier spacing, slots and symbol timing (3GPP TS 38.211 §4).

LTE has one subcarrier spacing (15 kHz). NR has a family of them:

    SCS = 15 kHz * 2^mu,   mu = 0, 1, 2, 3, 4  ->  15, 30, 60, 120, 240 kHz

Doubling the SCS halves the symbol length, so a slot (always 14 symbols
with normal CP) gets shorter: 1 ms, 0.5 ms, 0.25 ms, ... Short slots mean
low latency and robustness to Doppler (remember experiment 9 in the
OFDM project); long symbols mean a longer CP, which tolerates long
delay spreads (experiment 3). Low bands use 15/30 kHz, mmWave uses 120 kHz.

Timing basics: Tc = 1 / (480 kHz * 4096) is NR's basic time unit and
kappa = 64. The useful part of a symbol is 2048 * kappa * 2^-mu * Tc
(= 1 / SCS), and the normal CP is 144 * kappa * 2^-mu * Tc. Every 0.5 ms
the first symbol gets 16 * kappa * Tc extra CP so the half-subframes
line up exactly.
"""

from dataclasses import dataclass

TC = 1 / (480e3 * 4096)   # seconds
KAPPA = 64
SYMBOLS_PER_SLOT = 14     # normal cyclic prefix
SUBCARRIERS_PER_PRB = 12

# Maximum transmission bandwidth in PRBs, FR1 (TS 38.101-1 Table 5.3.2-1).
# {SCS kHz: {channel bandwidth MHz: PRBs}}
MAX_PRBS_FR1 = {
    15: {5: 25, 10: 52, 15: 79, 20: 106, 25: 133, 30: 160, 40: 216, 50: 270},
    30: {5: 11, 10: 24, 15: 38, 20: 51, 25: 65, 30: 78, 40: 106, 50: 133,
         60: 162, 80: 217, 90: 245, 100: 273},
    60: {10: 11, 15: 18, 20: 24, 25: 31, 30: 38, 40: 51, 50: 65, 60: 79,
         80: 107, 90: 121, 100: 135},
}


@dataclass(frozen=True)
class Numerology:
    mu: int

    def __post_init__(self):
        if self.mu not in range(5):
            raise ValueError("mu must be 0..4")

    @property
    def scs_khz(self) -> int:
        return 15 * 2**self.mu

    @property
    def slots_per_subframe(self) -> int:
        """Slots in 1 ms."""
        return 2**self.mu

    @property
    def slots_per_frame(self) -> int:
        """Slots in a 10 ms radio frame."""
        return 10 * self.slots_per_subframe

    @property
    def slot_duration_s(self) -> float:
        return 1e-3 / self.slots_per_subframe

    @property
    def useful_symbol_s(self) -> float:
        return 2048 * KAPPA * 2**-self.mu * TC

    @property
    def normal_cp_s(self) -> float:
        return 144 * KAPPA * 2**-self.mu * TC

    @property
    def long_cp_extra_s(self) -> float:
        return 16 * KAPPA * TC

    def symbol_durations_s(self, slot_index: int = 0) -> list[float]:
        """Duration (CP + useful part) of each of the 14 symbols in a slot.
        The first symbol of every 0.5 ms half-subframe is slightly longer."""
        symbols_per_half_subframe = 7 * 2**self.mu
        out = []
        for l in range(SYMBOLS_PER_SLOT):
            d = self.useful_symbol_s + self.normal_cp_s
            if (slot_index * SYMBOLS_PER_SLOT + l) % symbols_per_half_subframe == 0:
                d += self.long_cp_extra_s
            out.append(d)
        return out


def max_prbs(bandwidth_mhz: int, scs_khz: int) -> int:
    """How many PRBs fit in an FR1 channel (the rest is guard band)."""
    try:
        return MAX_PRBS_FR1[scs_khz][bandwidth_mhz]
    except KeyError:
        valid = {s: sorted(t) for s, t in MAX_PRBS_FR1.items()}
        raise ValueError(f"no FR1 entry for {bandwidth_mhz} MHz at {scs_khz} kHz; valid: {valid}") from None

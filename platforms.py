"""Platform, radio and cryptographic cost models used by the ASCEND emulator.

Every constant carries its source. Values marked ASSUMPTION are not taken from a
datasheet; the sensitivity scripts vary them.
"""
import csv, math, os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VDD = 3.0  # supply voltage [V]

# ---------------------------------------------------------------- platforms
# nRF52840: Nordic nRF52840 Product Specification v1.1 feature list and product brief.
#   CPU 52 uA/MHz (CoreMark, flash) at 64 MHz; radio 4.8 mA TX 0 dBm, 4.6 mA RX 1 Mbps
#   (DC/DC, 3 V); 9.6 mA TX +4 dBm and 14.8 mA TX +8 dBm (product brief v2.0);
#   1 uA idle with 32 kHz XO + RTC, 30 nA per 4 kB RAM retained (256 kB -> 1.9 uA).
# STM32WLE5: ST DS13105 Rev 6 feature list.
#   < 72 uA/MHz active (CoreMark) at 48 MHz; Stop2 + RTC 1.07 uA; RX 4.82 mA;
#   TX 15 mA at +10 dBm (LP PA), 87 mA at +20 dBm (HP PA, LoRa 125 kHz).
PLATFORMS = {
    'nrf52840': dict(
        name='nRF52840 (BLE)', f_cpu=64e6, i_cpu=52e-6 * 64, i_sleep=1.0e-6 + 1.9e-6,
        i_rx=4.6e-3, i_tx={0: 4.8e-3, 4: 9.6e-3, 8: 14.8e-3},
        i_hfxo=0.9e-3,             # ASSUMPTION: HFXO start-up + radio ramp-up current
        t_wake=1.0e-3,             # ASSUMPTION: HFXO start + radio ramp per radio event [s]
        t_stack=0.6e-3,            # ASSUMPTION: BLE stack CPU time per connection event [s]
        i_sense=20e-6,             # ASSUMPTION: always-on sensing front end (vital signs)
        radio='ble', battery_mAh=230.0,   # CR2032-class wearable cell (nominal)
        report_period=1.0,         # routine vital-sign report period [s]
    ),
    'stm32wl': dict(
        name='STM32WLE5 (LoRa)', f_cpu=48e6, i_cpu=72e-6 * 48, i_sleep=1.07e-6,
        i_rx=4.82e-3, i_tx={10: 15e-3, 14: 25e-3, 20: 87e-3},  # 14 dBm: ASSUMPTION (interpolated)
        i_hfxo=0.6e-3,             # ASSUMPTION: TCXO + regulator overhead
        t_wake=3.5e-3,             # ASSUMPTION: TCXO settle + PLL lock per radio event [s]
        t_stack=2.0e-3,            # ASSUMPTION: LoRa MAC CPU time per uplink [s]
        i_sense=3e-6,              # ASSUMPTION: duty-cycled sensing
        radio='lora', battery_mAh=2600.0,  # 2 x AA lithium (nominal)
        report_period=60.0,
    ),
}

# ---------------------------------------------------------------- BLE link
# Bit time per PHY; Coded S8 = 8 us/bit plus a long-range preamble/CI/TERM1 of 336 us.
BLE_PHY = {
    '2M': dict(t_bit=0.5e-6, t_fixed=(2 + 4) * 8 * 0.5e-6, sens=-89.0, gain_db=0.0),
    '1M': dict(t_bit=1.0e-6, t_fixed=(1 + 4) * 8 * 1.0e-6, sens=-95.0, gain_db=0.0),
    'S8': dict(t_bit=8.0e-6, t_fixed=336e-6, sens=-103.0, gain_db=0.0),
}
BLE_LL_OVH = 2 + 3          # LL header + CRC bytes (link-layer encryption off; ASCEND AEAD above it)
BLE_T_IFS = 150e-6
BLE_EMPTY_BITS = (2 + 3) * 8  # empty PDU from the central (header + CRC)


def ble_airtime(n_bytes, phy):
    p = BLE_PHY[phy]
    return p['t_fixed'] + (n_bytes + BLE_LL_OVH) * 8 * p['t_bit']


# ---------------------------------------------------------------- LoRa link
# Semtech AN1200.13 time-on-air; BW 125 kHz, CR 4/5, explicit header, CRC on,
# low-data-rate optimisation for SF >= 11. Sensitivities: typical SX126x at 125 kHz (ASSUMPTION
# within the datasheet's -148 dBm SF12/10.4 kHz figure).
LORA_SENS = {7: -124.0, 9: -129.0, 12: -137.0}
LORA_HDR = 5  # ASCEND frame header: 2 B address + 3 B frame counter (sent in clear)


def lora_toa(pl, sf, bw=125e3, cr=1, preamble=8, crc=1, ih=0):
    de = 1 if sf >= 11 else 0
    tsym = (2 ** sf) / bw
    n = 8 + max(math.ceil((8 * pl - 4 * sf + 28 + 16 * crc - 20 * ih) / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return (preamble + 4.25) * tsym + n * tsym


def lora_rx_window(sf, bw=125e3):
    """Class-A RX window with no downlink: open until 6 preamble symbols are missed."""
    return 6 * (2 ** sf) / bw


# ---------------------------------------------------------------- crypto cycles
def _fit_variant(rows, variant):
    """Least-squares fit cycles = c0 + c_ad*AD + c_m*M over the NIST LWC grid (AD, M <= 128 B),
    using for each variant the implementation/flag with the lowest enc(0:64)."""
    best = None
    for r in rows:
        if r['variant'] != variant:
            continue
        try:
            v = float(r['enc(0:64)'])
        except ValueError:
            continue
        if best is None or v < best[0]:
            best = (v, r)
    r = best[1]
    X, y, Xd, yd = [], [], [], []
    for ad in (0, 8, 16, 32, 64, 128):
        for m in (0, 8, 16, 32, 64, 128):
            try:
                ce, cd = float(r[f'enc({ad}:{m})']), float(r[f'dec({ad}:{m})'])
            except (ValueError, KeyError):
                continue
            X.append([1, ad, m]); y.append(ce); yd.append(cd)
    X = np.array(X, float)
    ce = np.linalg.lstsq(X, np.array(y), rcond=None)[0]
    cd = np.linalg.lstsq(X, np.array(yd), rcond=None)[0]
    pred = X @ ce
    r2 = 1 - np.sum((np.array(y) - pred) ** 2) / np.sum((np.array(y) - np.mean(y)) ** 2)
    return dict(impl=r['implementation'], cfg=r['config'], enc=ce.tolist(), dec=cd.tolist(), r2=float(r2),
                enc_0_16=float(r['enc(0:16)']), enc_0_64=float(r['enc(0:64)']))


def load_crypto_model(path=os.path.join(HERE, 'nist_lwc_nano33ble_ascon_aesgcm.csv')):
    rows = list(csv.DictReader(open(path)))
    m = {v: _fit_variant(rows, v) for v in ('ascon128av12', 'ascon128v12', 'ascon80pqv12', 'aes-gcm')}
    return m


# AES-128 software cost on Cortex-M4: ~33 cycles/byte per CTR pass (Schwabe & Stoffelen, SAC 2016,
# table implementations). CCM = CBC-MAC + CTR: B0 + AD blocks + M blocks authenticated, A0 + M blocks
# encrypted. Key expansion is done once per key and charged to re-keying.
AES_SW_CPB = 33.0
AES_KEYEXP_CYC = 1100.0          # ASSUMPTION
# Hardware AES (nRF52840 CryptoCell-310 / STM32WL AES): driver + DMA set-up dominates for short frames.
AES_HW_SETUP_CYC = 1500.0        # ASSUMPTION (varied 0.5x..2x in sens_hw.py)
AES_HW_PER_BLOCK_CYC = 40.0      # ASSUMPTION


def ccm_blocks(ad, m):
    auth = 1 + math.ceil((2 + ad) / 16) if ad > 0 else 1
    auth += math.ceil(m / 16)
    enc = 1 + math.ceil(m / 16)
    return auth + enc


class CryptoCost:
    """Cycles for one AEAD operation on a Cortex-M4 (same ISA on both platforms)."""

    def __init__(self, model):
        self.m = model

    def cycles(self, aead, ad, m, decrypt=False):
        if aead == 'aes-ccm-sw':
            return AES_SW_CPB * 16 * ccm_blocks(ad, m)
        if aead == 'aes-ccm-hw':
            return AES_HW_SETUP_CYC + AES_HW_PER_BLOCK_CYC * ccm_blocks(ad, m)
        if aead == 'aes256-ccm-hw':   # 14 rounds instead of 10
            return AES_HW_SETUP_CYC + 1.4 * AES_HW_PER_BLOCK_CYC * ccm_blocks(ad, m)
        key = {'ascon-aead128': 'ascon128av12', 'ascon-128': 'ascon128v12', 'ascon-80pq': 'ascon80pqv12'}[aead]
        c = self.m[key]['dec' if decrypt else 'enc']
        return max(c[0] + c[1] * ad + c[2] * m, 500.0)

    def rekey_cycles(self, aead):
        # one KDF call (Ascon-PRF / AES-CMAC) on a 32 B input plus key set-up
        if aead.startswith('aes'):
            return AES_KEYEXP_CYC + AES_SW_CPB * 16 * 4 * (0.1 if aead.endswith('hw') else 1.0) + (AES_HW_SETUP_CYC if aead.endswith('hw') else 0)
        return self.cycles(aead, 32, 0)


if __name__ == '__main__':
    cm = load_crypto_model()
    print(json.dumps(cm, indent=1))
    cc = CryptoCost(cm)
    for a in ('aes-ccm-sw', 'aes-ccm-hw', 'ascon-aead128', 'ascon-128', 'ascon-80pq'):
        print(a, [round(cc.cycles(a, 5, m)) for m in (16, 32, 64)])
    for sf in (7, 9, 12):
        print('SF', sf, [round(lora_toa(p, sf) * 1e3, 1) for p in (25, 33, 45)])
    print('BLE', [round(ble_airtime(n, p) * 1e6) for p in BLE_PHY for n in (25, 45)])

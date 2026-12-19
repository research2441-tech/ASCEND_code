"""Security levels, the ASCEND constrained controller and the fixed baselines."""
import itertools
import numpy as np
from platforms import PLATFORMS, VDD, CryptoCost
from emulator import LINKS, NOMINAL_LINK, BLE_T_IFS, per_from_margin, HDR_AD, BATCH
from platforms import ble_airtime, lora_toa, lora_rx_window, LORA_HDR, BLE_PHY, LORA_SENS

REKEY = {'nrf52840': (3600.0, 600.0, 60.0), 'stm32wl': (86400.0, 7200.0, 1800.0)}
KEYBITS = {'aes-ccm-hw': 128, 'aes-ccm-sw': 128, 'aes256-ccm-hw': 256, 'ascon-aead128': 128,
           'ascon-128': 128, 'ascon-80pq': 160}


def msg_level(platform, aead, tag, rekey_T, strict):
    l_tag = 1 if tag <= 8 else 3
    r = REKEY[platform]
    l_rk = 3 if rekey_T <= r[2] else (2 if rekey_T <= r[1] else 1)
    l_key = 3 if KEYBITS[aead] > 128 else 2
    l_rp = 3 if strict else 2
    return min(l_tag, l_rk, l_key, l_rp)


def required_level(sens, threat):
    return min(3, sens + (1 if threat else 0))


class Fixed:
    """Static provisioning: one (AEAD, tag) for every payload, constant link and re-key interval."""

    def __init__(self, platform, aead, tag, rekey_idx, strict, name):
        self.platform, self.aead, self.tag, self.name = platform, aead, tag, name
        self.act = dict(link=NOMINAL_LINK, limiter=False, strict=strict,
                        rekey_T=REKEY[platform][rekey_idx], evade=False, monitor='none')

    def decide(self, obs):
        return self.act, (lambda sens: (self.aead, self.tag))


def make_fixed(platform):
    return {
        'Fixed AES-CCM (HW)': Fixed(platform, 'aes-ccm-hw', 8, 1, False, 'Fixed AES-CCM (HW)'),
        'Fixed AES-CCM (SW)': Fixed(platform, 'aes-ccm-sw', 8, 1, False, 'Fixed AES-CCM (SW)'),
        'Fixed Ascon': Fixed(platform, 'ascon-aead128', 16, 1, False, 'Fixed Ascon'),
        'Fixed AES-256-CCM max': Fixed(platform, 'aes256-ccm-hw', 16, 2, True, 'Fixed AES-256-CCM max'),
        'Fixed Ascon-80pq max': Fixed(platform, 'ascon-80pq', 16, 2, True, 'Fixed Ascon-80pq max'),
    }


class Ascend:
    """Picks, every step, the node-level action (link, limiter, strict replay check, re-key
    interval, evasion) and a per-sensitivity (AEAD, tag) that minimise predicted energy per
    second subject to (i) every payload class meeting its required security level for the
    current threat estimate, (ii) delivery probability >= rho, and (iii) containment: the
    wake-up limiter on under a suspected denial-of-sleep or replay flood, evasion under a
    suspected jammer."""

    def __init__(self, platform, crypto_model, menu=('ascon-aead128', 'ascon-80pq'), adapt_link=True,
                 relax=True, monitor='trace', infer_cycles=0.0, name='ASCEND'):
        self.platform, self.name = platform, name
        self.ble = platform == 'nrf52840'
        self.cc = CryptoCost(crypto_model)
        self.menu, self.adapt_link, self.relax = menu, adapt_link, relax
        self.monitor, self.infer_cycles = monitor, infer_cycles
        p = PLATFORMS[platform]
        self.p = p
        rate1 = 1 / p['report_period']
        rate2 = (1 / 4.0) if self.ble else (1 / 300.0)
        self.rates = {1: rate1, 2: rate2}
        self.sizes = {1: 16 if self.ble else 12, 2: 64 if self.ble else 32}
        self.rho = {1: 0.99, 2: 0.999} if self.ble else {1: 0.90, 2: 0.95}
        self.combos = list(itertools.product(range(len(LINKS[platform])) if adapt_link else [NOMINAL_LINK],
                                             (False, True), (False, True), range(3), (False, True), (False, True)))
        self.rho_jam1 = 0.9      # store-and-forward: routine vitals tolerate more loss under jamming
        self.opts = [(a, t) for a in menu for t in (8, 16)]
        self._cache = {}

    def _e_msg(self, aead, tag, link, sens, mult=1):
        key = (aead, tag, link, sens, mult)
        if key in self._cache:
            return self._cache[key]
        p = self.p
        phy, pw = LINKS[self.platform][link]
        size = self.sizes[sens] * mult
        nb = 4 + 1 + size + tag
        e = self.cc.cycles(aead, HDR_AD, size) / p['f_cpu'] * p['i_cpu'] * VDD
        if self.ble:
            e += (ble_airtime(nb, phy) * p['i_tx'][pw] + BLE_T_IFS * p['i_hfxo'] + ble_airtime(0, phy) * p['i_rx']
                  + p['t_wake'] * p['i_hfxo'] + p['t_stack'] * p['i_cpu']) * VDD
        else:
            e += (lora_toa(nb + LORA_HDR, phy) * p['i_tx'][pw] + (lora_rx_window(phy) + lora_rx_window(12)) * p['i_rx']
                  + p['t_wake'] * p['i_hfxo'] + p['t_stack'] * p['i_cpu']) * VDD
        self._cache[key] = e
        return e

    def _e_rekey(self, link):
        p = self.p
        phy, pw = LINKS[self.platform][link]
        if self.ble:
            t_tx, t_rx = ble_airtime(32, phy), ble_airtime(40, phy)
        else:
            t_tx, t_rx = lora_toa(32 + LORA_HDR, phy), lora_toa(40 + LORA_HDR, phy)
        return (t_tx * p['i_tx'][pw] + t_rx * p['i_rx'] + p['t_wake'] * p['i_hfxo']) * VDD

    def _p_ok(self, link, margin_nom, jam):
        phy, pw = LINKS[self.platform][link]
        nphy, npw = LINKS[self.platform][NOMINAL_LINK]
        sens = BLE_PHY[phy]['sens'] if self.ble else LORA_SENS[phy]
        nsens = BLE_PHY[nphy]['sens'] if self.ble else LORA_SENS[nphy]
        m = margin_nom + (pw - npw) - (sens - nsens)
        p = 1 - per_from_margin(m)
        if jam:
            from emulator import JAM_MEAN, SIR_REQ
            pr = m + sens
            sir = pr - JAM_MEAN[self.platform]
            p_lost = 1.0 / (1.0 + np.exp((sir - SIR_REQ[phy]) / 1.5))
            p *= 1 - 0.7 * 0.6 * p_lost
        return p

    def decide(self, obs):
        """obs: threat (bool), cls ('dos'|'replay'|'jam'|'unknown'|None), margin_nom (estimated)."""
        threat, cls = obs['threat'], obs.get('cls')
        jam = threat and cls in ('jam', 'unknown')
        best = None
        fallback = None
        for link, limiter, strict, rk, evade, batch in self.combos:
            if threat and cls in ('dos', 'replay', 'unknown') and not limiter:
                continue
            if jam and not evade:
                continue
            if (not threat) and (limiter or evade):
                continue
            if batch and not (threat and cls == 'jam'):
                continue
            B = BATCH[self.platform] if batch else 1
            rekey_T = REKEY[self.platform][rk]
            p_ok = self._p_ok(link, obs['margin_nom'], jam)
            e_rate, feasible, choice = 0.0, True, {}
            rel_ok = True
            for sens in (1, 2):
                req = required_level(sens, threat)
                if not self.relax:
                    req = max(req, 2)
                rho = self.rho_jam1 if (jam and sens == 1) else self.rho[sens]
                if self.ble:
                    tries = 8 if jam else 4          # more retries across connection events under jamming
                else:
                    tries = 3 if (jam and sens == 2) else 1   # sensitive LoRa frames go confirmed under jamming
                if 1 - (1 - p_ok) ** tries < rho:
                    rel_ok = False
                mult = B if sens == 1 else 1
                cand = [(self._e_msg(a, t, link, sens, mult), a, t) for a, t in self.opts
                        if msg_level(self.platform, a, t, rekey_T, strict) >= req]
                if not cand:
                    feasible = False
                    break
                e, a, t = min(cand)
                choice[sens] = (a, t)
                e_rate += self.rates[sens] / mult * e / max(p_ok, 1e-3) * (1.0 if self.ble or not (jam and sens == 2) else 1.15)
            if not feasible:
                continue
            e_rate += self._e_rekey(link) / rekey_T
            if not rel_ok:   # remember the most reliable security-feasible action, cheapest among ties
                cand_fb = (-round(p_ok, 3), e_rate, link, limiter, strict, rekey_T, evade, batch, dict(choice))
                if fallback is None or cand_fb[:2] < fallback[:2]:
                    fallback = cand_fb
                continue
            e_rate += (1e-9 if strict else 0.0) + (2e-9 if limiter else 0.0)  # tie-break towards off
            if best is None or e_rate < best[0]:
                best = (e_rate, link, limiter, strict, rekey_T, evade, batch, dict(choice))
        if best is None:   # nothing meets reliability: most reliable action that meets security and containment
            best = fallback[1:]
        _, link, limiter, strict, rekey_T, evade, batch, choice = best
        act = dict(link=link, limiter=limiter, strict=strict, rekey_T=rekey_T, evade=evade, batch=batch,
                   tries=8 if (self.ble and jam) else 4, confirm2=(not self.ble) and jam,
                   monitor=self.monitor, infer_cycles=self.infer_cycles)
        return act, (lambda sens, c=choice: c[1 if sens == 1 else 2])

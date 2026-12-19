"""Event-level energy, supply-current and counter emulator for one medical IoT node.

Each step the policy fixes node-level actions (link setting, wake-up rate limiter,
strict replay check, re-key interval) and a per-sensitivity (AEAD, tag) choice. The
emulator lays out every radio, CPU and crypto event of the step, charges it at the
platform's datasheet currents (scaled by slow drifts), and produces three views:

* ground truth: the charge drawn, as a high-resolution power analyser would record it;
* the on-device view: a shunt + RC low-pass + 12-bit ADC trace sampled at f_s;
* the software view: radio-event counters and an application-level power-state
  estimate (Energest-style). Link-layer events handled inside the radio stack
  (empty PDUs with the more-data bit, LL retransmissions, preamble-triggered window
  extensions) do not reach the application, so only a fraction is counted there.
"""
import math
import numpy as np
from platforms import (PLATFORMS, VDD, ble_airtime, lora_toa, lora_rx_window, BLE_PHY, LORA_SENS,
                       LORA_HDR, BLE_T_IFS, CryptoCost)

LINKS = {
    'nrf52840': [('2M', 0), ('1M', 0), ('1M', 4), ('S8', 8)],
    'stm32wl': [(7, 14), (9, 14), (12, 14), (9, 20)],
}
NOMINAL_LINK = 1
# SIR needed to survive a wideband jammer (BLE: GFSK capture; LoRa: demodulation SNR limit)
SIR_REQ = {'2M': 10.0, '1M': 8.0, 'S8': 2.0, 7: -7.5, 9: -12.5, 12: -20.0}
JAM_MEAN = {'nrf52840': -80.0, 'stm32wl': -112.0}   # jammer power at the receiver [dBm]
# fraction of attack-induced radio activity that reaches application-level counters (ASSUMPTION)
VISIBLE = {'nrf52840': dict(dos=0.2, retx=0.3), 'stm32wl': dict(dos=0.5, retx=1.0)}
ADC = {'nrf52840': dict(fs=50.0, tau=0.040, full=40e-3, noise=3e-6),
       'stm32wl': dict(fs=5.0, tau=0.200, full=120e-3, noise=5e-6)}
BATCH = {'nrf52840': 4, 'stm32wl': 2}   # routine reports aggregated per frame under jamming
HDR_AD = 5          # associated data: 4 B counter + 1 B type
DL_SIZE = 24        # legitimate downlink payload [B]
REKEY_UP, REKEY_DN = 32, 40


def per_from_margin(m):
    return 1.0 / (1.0 + np.exp(1.5 * (m - 2.0)))


class Node:
    def __init__(self, platform, crypto_model, rng, dev_spread=True):
        self.p = PLATFORMS[platform]
        self.name = platform
        self.ble = platform == 'nrf52840'
        self.cc = CryptoCost(crypto_model)
        self.rng = rng
        # per-device deviation of real currents from datasheet values (+-5 %)
        self.dev = rng.normal(1.0, 0.05, 4) if dev_spread else np.ones(4)  # cpu, rx, tx, sleep
        self.key_age = 0.0
        self.adc = ADC[platform]
        self.pending_dl = 0       # LoRa: legitimate downlinks waiting for the next RX1
        self.dl_delay = []        # latency of legitimate downlinks [s]
        self.dl_wait_since = []
        self.batch_buf = 0

    # ------------------------------------------------------------ helpers
    def _tx_current(self, pw):
        return self.p['i_tx'][pw] * self.dev[2]

    def _link_ok_prob(self, link, pl, jam_q, evade):
        phy, pw = LINKS[self.name][link]
        sens = BLE_PHY[phy]['sens'] if self.ble else LORA_SENS[phy]
        pr = pw - pl
        p_noise = per_from_margin(pr - sens)
        p_jam = 0.0
        if jam_q > 0:
            sir = pr - JAM_MEAN[self.name]
            p_lost = 1.0 / (1.0 + math.exp((sir - SIR_REQ[phy]) / 1.5))
            p_jam = jam_q * (0.6 if evade else 1.0) * p_lost
        return (1 - p_noise) * (1 - p_jam), pr - sens

    def airtime(self, link, nbytes):
        phy, _ = LINKS[self.name][link]
        if self.ble:
            return ble_airtime(nbytes, phy)
        return lora_toa(nbytes + LORA_HDR, phy)

    # ------------------------------------------------------------ one step
    def step(self, sc, i, act, msg_policy):
        """act: dict(link, limiter, strict, rekey_T, evade); msg_policy(sens) -> (aead, tag)."""
        dt = sc['dt']
        p, dev = self.p, self.dev
        g = sc['drift_gain'][i]
        i_cpu, i_rx, i_wake = p['i_cpu'] * dev[0] * g, p['i_rx'] * dev[1] * g, p['i_hfxo'] * g
        i_sleep = p['i_sleep'] * dev[3] * sc['drift_sleep'][i] + p['i_sense']
        f = p['f_cpu']
        link = act['link']
        phy, pw = LINKS[self.name][link]
        i_tx = self._tx_current(pw) * g
        att = sc['att'][i]
        a_int = sc['att_int'][i]
        jam_q = a_int if att == 3 else 0.0
        p_ok, margin = self._link_ok_prob(link, sc['pl'][i], jam_q, act.get('evade', False))
        rng = self.rng

        ev = []          # (duration, current, kind, visible_to_app)
        cnt = dict(tx=0, retx=0, rx_wake=0, rx_ok=0, rx_junk=0, replay=0, authf=0, txfail=0)
        sec = dict(crypto=0.0, bytes=0.0, rekey=0.0, verify=0.0)  # security-attributable energy [J]
        out = dict(delivered=0, lost=0, sent=0, lat=[], alarm_lat=[], under=0, msgs=0, sens2_msgs=0)

        def add(d, cur, kind, vis=True):
            ev.append((d, cur, kind, vis))

        def crypto_ev(aead, ad, m, decrypt=False, scale=1.0):
            cyc = self.cc.cycles(aead, ad, m, decrypt) * scale
            d = cyc / f
            add(d, i_cpu, 'cpu')
            return d * i_cpu * VDD

        # ---------------- uplink reports
        n_rout = int(sc['rep_routine'][i])
        B = BATCH[self.name] if act.get('batch', False) else 1
        out['msgs'] += n_rout + int(sc['rep_sens2'][i]) + int(sc['alarms'][i])
        frames = []
        if B == 1:
            if self.batch_buf:     # flush what was queued while batching
                frames.append((1, sc['size1'] * self.batch_buf, self.batch_buf))
                self.batch_buf = 0
            frames += [(1, sc['size1'], 1)] * n_rout
        else:
            self.batch_buf += n_rout
            while self.batch_buf >= B:
                frames.append((1, sc['size1'] * B, B))
                self.batch_buf -= B
        msgs = frames + [(2, sc['size2'], 1)] * int(sc['rep_sens2'][i]) + [(3, 20, 1)] * int(sc['alarms'][i])
        for kind, size, nrep in msgs:
            sens = 1 if kind == 1 else 2
            aead, tag = msg_policy(sens)
            nbytes = 4 + 1 + size + tag
            e_c = crypto_ev(aead, HDR_AD, size)
            sec['crypto'] += e_c
            confirmed = (kind == 3) or self.ble or (kind == 2 and act.get('confirm2', False))
            max_att = act.get('tries', 4) if self.ble else (3 if confirmed else 1)
            t_air = self.airtime(link, nbytes)
            t_tag = t_air - self.airtime(link, nbytes - tag - 4)   # airtime of tag + counter bytes
            ok = False
            for a in range(max_att):
                add(p['t_wake'], i_wake, 'wake')
                add(p['t_stack'], i_cpu, 'cpu')
                add(t_air, i_tx, 'tx')
                sec['bytes'] += t_tag * i_tx * VDD
                cnt['tx'] += 1
                if a > 0:
                    vis = rng.random() < (VISIBLE[self.name]['retx'] if self.ble else (1.0 if confirmed else 0.0))
                    if vis:
                        cnt['retx'] += 1
                    ev[-1] = (t_air, i_tx, 'tx', vis)
                    ev[-2] = (p['t_stack'], i_cpu, 'cpu', vis)
                    ev[-3] = (p['t_wake'], i_wake, 'wake', vis)
                success = rng.random() < p_ok
                if self.ble:
                    add(BLE_T_IFS, i_wake, 'ifs', a == 0)
                    add(ble_airtime(0, phy) + 40e-6, i_rx, 'rx', a == 0)
                    if a == 0:
                        cnt['rx_wake'] += 1
                else:
                    # class-A windows; an ACK or a queued downlink is received in RX1
                    w1 = lora_rx_window(phy)
                    dl_here = (confirmed and success) or (self.pending_dl > 0 and success)
                    if dl_here:
                        dsz = 13 if confirmed else DL_SIZE + 5 + 8
                        w1 = lora_toa(dsz, phy)
                        cnt['rx_ok'] += 1
                        if self.pending_dl > 0 and not confirmed:
                            self.pending_dl -= 1
                            self._dl_done(sc['t'][i])
                    add(w1, i_rx, 'rx')
                    cnt['rx_wake'] += 1
                    hit = self._lora_window_attack(sc, i, act, phy, w1)
                    if not dl_here:
                        add(lora_rx_window(12), i_rx, 'rx')
                        cnt['rx_wake'] += 1
                        self._lora_window_attack(sc, i, act, 12, lora_rx_window(12))
                    if confirmed and success and act['limiter'] and rng.random() < 0.05:
                        success = False      # shortened windows miss a weak ACK now and then
                if success:
                    ok = True
                    break
            out['sent'] += nrep
            if ok:
                out['delivered'] += nrep
                per_try = (1.0 if self.ble else 3.0)
                lat = a * per_try + t_air + (0.5 * (nrep - 1) * self.p['report_period'] if nrep > 1 else 0.0)
                out['lat'].append(lat)
                if kind == 3:
                    out['alarm_lat'].append(lat)
            else:
                out['lost'] += nrep
                if confirmed:
                    cnt['txfail'] += 1     # the stack reports a frame it could not deliver
            add(2000 / f, i_cpu, 'cpu')   # framing, sensor read-out

        # ---------------- legitimate downlinks (BLE: in connection events; LoRa: queued for RX1)
        n_dl = int(sc['legit_dl'][i])
        if self.ble:
            for _ in range(n_dl):
                aead, tag = msg_policy(1)
                add(ble_airtime(4 + 1 + DL_SIZE + tag, phy), i_rx, 'rx')
                cnt['rx_wake'] += 1
                cnt['rx_ok'] += 1
                sec['verify'] += crypto_ev(aead, HDR_AD, DL_SIZE, decrypt=True)
                self.dl_delay.append(rng.uniform(0, 5.0) if act['limiter'] else rng.uniform(0, 1.0))
        else:
            for _ in range(n_dl):
                self.pending_dl += 1
                self.dl_wait_since.append(sc['t'][i])
        if sc['ota'][i]:
            if self.ble:
                for _ in range(int(5 * dt)):
                    add(ble_airtime(60, phy), i_rx, 'rx')
                    cnt['rx_wake'] += 1
                    cnt['rx_ok'] += 1
                    add(3000 / f, i_cpu, 'cpu')
            else:
                add(min(dt, 15.0), i_rx, 'rx')        # class-C listening window for a multicast check
                cnt['rx_wake'] += 1
                cnt['rx_ok'] += 3

        # ---------------- re-keying
        self.key_age += dt
        if self.key_age >= act['rekey_T']:
            self.key_age = 0.0
            aead, _ = msg_policy(2)
            e0 = sum(d * c for d, c, _, _ in ev) * VDD
            add(self.cc.rekey_cycles(aead) / f, i_cpu, 'cpu')
            add(p['t_wake'], i_wake, 'wake')
            add(self.airtime(link, REKEY_UP), i_tx, 'tx')
            if self.ble:
                add(ble_airtime(REKEY_DN, phy), i_rx, 'rx')
            else:
                add(lora_toa(REKEY_DN + LORA_HDR, phy), i_rx, 'rx')
            add(self.cc.cycles(aead, HDR_AD, REKEY_DN, True) / f, i_cpu, 'cpu')
            cnt['tx'] += 1
            cnt['rx_wake'] += 1
            cnt['rx_ok'] += 1
            sec['rekey'] += sum(d * c for d, c, _, _ in ev) * VDD - e0

        # ---------------- attacks that cost receive energy (BLE; LoRa ones act inside RX windows)
        if self.ble and att in (1, 2):
            n_a = rng.poisson(a_int * dt)
            if act['limiter']:
                n_a = min(n_a, rng.poisson(0.2 * dt))
            for _ in range(n_a):
                if att == 1:   # denial of sleep: LL keeps the event open (MD bit) / bogus control PDUs
                    vis = rng.random() < VISIBLE['nrf52840']['dos']
                    add(p['t_wake'] * 0.5, i_wake, 'wake', vis)
                    add(0.3e-3 if act['limiter'] else 1.2e-3, i_rx, 'rx', vis)
                    add(0.1e-3, i_cpu, 'cpu', vis)
                    if vis:
                        cnt['rx_wake'] += 1
                        cnt['rx_junk'] += 1
                else:          # replayed (or forged) data frames reach the application
                    add(p['t_wake'] * 0.5, i_wake, 'wake')
                    add(ble_airtime(4 + 1 + DL_SIZE + 16, phy), i_rx, 'rx')
                    aead, _ = msg_policy(1)
                    if act['strict']:
                        sec['verify'] += crypto_ev(aead, 0, 0, scale=300.0 / max(self.cc.cycles(aead, 0, 0), 1))
                    else:
                        sec['verify'] += crypto_ev(aead, HDR_AD, DL_SIZE, decrypt=True)
                    cnt['rx_wake'] += 1
                    if rng.random() < 0.8:
                        cnt['replay'] += 1
                    else:
                        cnt['authf'] += 1

        # ---------------- monitoring cost (only for policies that run the trace detector)
        if act.get('monitor', 'none') == 'trace':
            fs = self.adc['fs']
            add(fs * dt * 12e-6, 1.0e-3, 'adc')                       # SAADC conversions (ASSUMPTION 1 mA, 12 us)
            add(fs * dt * 50 / f, i_cpu, 'cpu')                       # feature accumulation, 50 cycles/sample
        if act.get('monitor', 'none') in ('trace', 'sw'):
            add(act.get('infer_cycles', 0) / f, i_cpu, 'cpu')        # autoencoder / rule evaluation

        # ---------------- totals and the three views
        busy = sum(d for d, _, _, _ in ev)
        q_active = sum(d * c for d, c, _, _ in ev)
        q = q_active + max(dt - busy, 0.0) * i_sleep
        e_total = q * VDD
        feats_trace = self._adc_features(ev, dt, i_sleep)
        q_sw = 0.0
        for d, c, kind, vis in ev:
            if vis:
                base = {'cpu': p['i_cpu'], 'rx': p['i_rx'], 'tx': p['i_tx'][pw], 'wake': p['i_hfxo'],
                        'ifs': p['i_hfxo'], 'adc': 1.0e-3}[kind]
                q_sw += d * base
        q_sw += max(dt - busy, 0.0) * (p['i_sleep'] + p['i_sense'])
        return dict(e=e_total, q=q, sec=sec, cnt=cnt, out=out, trace=feats_trace,
                    sw_mean=q_sw / dt, margin=margin, p_ok=p_ok)

    def _dl_done(self, now):
        if self.dl_wait_since:
            self.dl_delay.append(now - self.dl_wait_since.pop(0))

    def _lora_window_attack(self, sc, i, act, sf, w):
        att = sc['att'][i]
        if att not in (1, 2):
            return False
        if self.rng.random() >= sc['att_int'][i]:
            return False
        p = self.p
        g = sc['drift_gain'][i]
        i_rx = p['i_rx'] * self.dev[1] * g
        full = lora_toa(51 + LORA_HDR, sf)
        ext = (0.25 if act['limiter'] else 1.0) * max(full - w, 0.0)
        if att == 1:
            vis = self.rng.random() < VISIBLE['stm32wl']['dos']
            self._pending_ev.append((ext, i_rx, 'rx', vis))
            if vis:
                self._pending_cnt['rx_junk'] += 1
        else:
            self._pending_ev.append((ext, i_rx, 'rx', True))
            self._pending_cnt['replay'] += 1
        return True

    def _adc_features(self, ev, dt, i_sleep):
        """Place the events at random offsets, low-pass them (RC, tau) and sample at fs."""
        fs, tau = self.adc['fs'], self.adc['tau']
        ns = int(round(fs * dt))
        ts = (np.arange(ns) + 0.5) / fs
        y = np.full(ns, i_sleep)
        if ev:
            # procedures start at random offsets; events inside one list are mostly sequential
            starts = np.sort(self.rng.uniform(0, max(dt - 0.02, 1e-3), len(ev)))
            for (d, c, _, _), s in zip(ev, starts):
                e = s + d
                a = ts >= s
                if not a.any():
                    continue
                inside = a & (ts < e)
                after = ts >= e
                y[inside] += c * (1 - np.exp(-(ts[inside] - s) / tau))
                y[after] += c * (np.exp(-(ts[after] - e) / tau) - np.exp(-(ts[after] - s) / tau))
        y = y * self.rng.normal(1.0, 0.01) + self.rng.normal(0, self.adc['noise'], ns) + y * self.rng.normal(0, 0.01, ns)
        lsb = self.adc['full'] / 4096.0
        y = np.clip(np.round(y / lsb) * lsb, 0, self.adc['full'])
        return np.array([y.mean(), y.std(), y.max(), np.mean(y > 0.3e-3)])


def run_policy_step(node, sc, i, act, msg_policy):
    """Wrapper that collects the LoRa in-window attack events produced during the step."""
    node._pending_ev = []
    node._pending_cnt = dict(rx_junk=0, replay=0)
    r = node.step(sc, i, act, msg_policy)
    if node._pending_ev:
        extra_q = sum(d * c for d, c, _, _ in node._pending_ev)
        r['q'] += extra_q
        r['e'] += extra_q * VDD
        if sc['att'][i] == 2:
            aead, _ = msg_policy(1)
            n = len(node._pending_ev)
            cyc = (300.0 if act['strict'] else node.cc.cycles(aead, HDR_AD, 51, True)) * n
            e_v = cyc / node.p['f_cpu'] * node.p['i_cpu'] * VDD
            r['e'] += e_v
            r['sec']['verify'] += e_v
        vis_q = sum(d * node.p['i_rx'] for d, c, _, v in node._pending_ev if v)
        r['sw_mean'] += vis_q / sc['dt']
        # the ADC sees the extension: add its charge to the sampled mean, std and active fraction
        tr = r['trace']
        tr[0] += extra_q / sc['dt']
        tr[3] = min(1.0, tr[3] + sum(d for d, _, _, _ in node._pending_ev) / sc['dt'])
        tr[2] = max(tr[2], node.p['i_rx'])
        r['cnt']['rx_junk'] += node._pending_cnt['rx_junk']
        r['cnt']['replay'] += node._pending_cnt['replay']
        r['cnt']['rx_wake'] += node._pending_cnt['rx_junk'] + node._pending_cnt['replay']
    return r

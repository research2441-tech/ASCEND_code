"""Closed-loop simulation of one policy on one scenario, and the training-data generator."""
import numpy as np
from emulator import Node, run_policy_step, LINKS, NOMINAL_LINK
from platforms import PLATFORMS, BLE_PHY, LORA_SENS
from controller import REKEY, msg_level, required_level
from detector import step_features, W, STRIDE, Alarm, attribute, gate_stat, apply_calib


def nominal_margin(platform, pl):
    phy, pw = LINKS[platform][NOMINAL_LINK]
    sens = BLE_PHY[phy]['sens'] if platform == 'nrf52840' else LORA_SENS[phy]
    return pw - pl - sens


class Explorer:
    """Random actions held for a while: benign training data that covers the controller's
    own action space, so that the detector does not learn to flag ASCEND's adaptations."""

    def __init__(self, platform, rng, hold):
        self.platform, self.rng, self.hold = platform, rng, hold
        self.k = 0
        self.cur = None

    def decide(self, obs):
        if self.cur is None or self.k % self.hold == 0:
            r = self.rng
            menu = ['ascon-aead128', 'ascon-80pq', 'aes-ccm-hw']
            ch = {1: (menu[r.integers(3)], int(r.choice([8, 16]))), 2: (menu[r.integers(3)], int(r.choice([8, 16])))}
            act = dict(link=int(r.integers(len(LINKS[self.platform]))), limiter=bool(r.random() < 0.3),
                       strict=bool(r.random() < 0.5), rekey_T=REKEY[self.platform][int(r.integers(3))],
                       evade=bool(r.random() < 0.3), batch=bool(r.random() < 0.2), monitor='trace', infer_cycles=0.0)
            self.cur = (act, (lambda sens, c=ch: c[1 if sens == 1 else 2]))
        self.k += 1
        return self.cur


class AEDetector:
    """Screen-then-confirm: the autoencoder runs only when the cheap gate statistic exceeds its
    benign quantile; cost_per_step tells the emulator how many CPU cycles the detector used."""

    def __init__(self, ae, scaler, idx, tau_hi, tau_lo, ref_mu, ref_sd, h, gate_th=None, ae_cycles=0.0, ab=None):
        self.ae, self.scaler, self.idx, self.ab = ae, scaler, idx, ab
        self.alarm = Alarm(tau_hi, tau_lo, k=2, h=h)
        self.ref_mu, self.ref_sd = ref_mu, ref_sd
        self.cls = None
        self.last = 0.0
        self.gate_th, self.ae_cycles = gate_th, ae_cycles
        self.gate_cycles = 4.0 * W * len(idx)
        self.cost_per_step = self.gate_cycles / STRIDE
        self.n_eval = 0
        self.n_open = 0
        self.k_on = 0
        self.on_every = 8

    def update(self, F, i):
        if i >= W - 1 and (i - (W - 1)) % STRIDE == 0:
            fw = F[i - W + 1:i + 1]
            fc = apply_calib(fw, self.ab) if self.ab is not None else fw
            xs = self.scaler(fc[:, self.idx])
            self.n_eval += 1
            if self.alarm.on:
                self.k_on += 1
                if self.k_on % self.on_every:       # while the alarm holds, confirm only every on_every-th time
                    self.cost_per_step = self.gate_cycles / STRIDE
                    return self.alarm.on, self.cls, self.last
            else:
                self.k_on = 0
            if self.gate_th is None or gate_stat(xs) > self.gate_th or self.alarm.on:
                self.n_open += 1
                self.last = self.ae.score(xs)
                self.cost_per_step = (self.gate_cycles + self.ae_cycles) / STRIDE
            else:
                self.last = 0.0
                self.cost_per_step = self.gate_cycles / STRIDE
            on = self.alarm.update(self.last)
            if on:   # re-attribute at every confirmation so a class from an earlier attack does not persist;
                c = attribute(fw, self.ref_mu, self.ref_sd)   # an inconclusive result keeps the previous class
                if c != 'unknown' or self.cls is None:
                    self.cls = c
            if not on:
                self.cls = None
        return self.alarm.on, self.cls, self.last


class ThresholdDetector:
    def __init__(self, ct, h):
        self.ct = ct
        self.alarm = Alarm(1.0, 0.7, k=2, h=h)
        self.cls = None
        self.last = 0.0

    def update(self, F, i):
        if i >= W - 1 and (i - (W - 1)) % STRIDE == 0:
            fw = F[i - W + 1:i + 1]
            s, c = self.ct.score(fw)
            self.last = s
            on = self.alarm.update(s)
            if on and (self.cls is None or s > 1.0):   # re-attribute whenever a counter exceeds its threshold
                self.cls = {'junk': 'dos', 'replay': 'replay', 'retx': 'jam', 'wake': 'unknown'}[c]
            if not on:
                self.cls = None
        return self.alarm.on, self.cls, self.last


class Oracle:
    def __init__(self, sc):
        self.sc = sc

    def update(self, F, i):
        a = int(self.sc['att'][i])
        return a > 0, (None if a == 0 else ['none', 'dos', 'replay', 'jam'][a]), float(a > 0)


HOLD_S = {'nrf52840': 300.0, 'stm32wl': 3600.0}   # containment kept this long after the alarm clears


def simulate(platform, sc, policy, crypto_model, node_seed, detector=None, keep_features=False, hold=True):
    rng = np.random.default_rng(node_seed)
    node = Node(platform, crypto_model, rng)
    n = sc['n']
    F = np.zeros((n, 14))
    rec = {k: np.zeros(n) for k in ('e', 'sec_crypto', 'sec_bytes', 'sec_rekey', 'sec_verify', 'threat', 'score',
                                       'link', 'limiter', 'strict', 'under', 'msgs', 'delivered', 'sent', 'lost')}
    cls_rec = [None] * n
    lat, alarm_lat = [], []
    threat, cls = False, None
    margin_rng = np.random.default_rng(node_seed + 7)
    decide_cache = {}
    hold_until, held_cls = -1.0, None
    for i in range(n):
        m_est = nominal_margin(platform, sc['pl'][max(i - 1, 0)]) + margin_rng.normal(0, 1.5)
        obs = dict(threat=threat, cls=cls, margin_nom=m_est)
        if hasattr(policy, 'combos'):
            key = (threat, cls, round(m_est * 2) / 2)
            if key not in decide_cache:
                obs['margin_nom'] = key[2]
                decide_cache[key] = policy.decide(obs)
            act, mp = decide_cache[key]
        else:
            act, mp = policy.decide(obs)
        if detector is not None and hasattr(detector, 'cost_per_step') and act.get('monitor', 'none') != 'none':
            act = dict(act, infer_cycles=detector.cost_per_step)
        r = run_policy_step(node, sc, i, act, mp)
        F[i] = step_features(r)
        if detector is not None:
            d_on, d_cls, s = detector.update(F, i)
            rec['score'][i] = s
            t_now = sc['t'][i]
            if d_on:
                hold_until = t_now + (HOLD_S[platform] if hold else 0.0)
                held_cls = d_cls if d_cls is not None else held_cls
                threat, cls = True, held_cls
            elif t_now < hold_until:
                threat, cls = True, held_cls
            else:
                threat, cls, held_cls = False, None, None
        rec['threat'][i] = threat
        cls_rec[i] = cls
        rec['e'][i] = r['e']
        for k in ('crypto', 'bytes', 'rekey', 'verify'):
            rec['sec_' + k][i] = r['sec'][k]
        rec['link'][i], rec['limiter'][i], rec['strict'][i] = act['link'], act['limiter'], act['strict']
        o = r['out']
        rec['msgs'][i], rec['delivered'][i], rec['sent'][i], rec['lost'][i] = o['msgs'], o['delivered'], o['sent'], o['lost']
        lat += o['lat']
        alarm_lat += o['alarm_lat']
        # exposure: payloads protected below the level the TRUE threat state requires
        true_threat = sc['att'][i] > 0
        und = 0
        for sens, cnt in ((1, sc['rep_routine'][i]), (2, sc['rep_sens2'][i] + sc['alarms'][i])):
            if cnt:
                a, t = mp(sens)
                if msg_level(platform, a, t, act['rekey_T'], act['strict']) < required_level(sens, true_threat):
                    und += cnt
        rec['under'][i] = und
    rec['lat'] = np.array(lat)
    rec['alarm_lat'] = np.array(alarm_lat)
    rec['dl_delay'] = np.array(node.dl_delay)
    rec['gate_open'] = (detector.n_open / max(detector.n_eval, 1)) if hasattr(detector, 'n_open') else np.nan
    rec['cls'] = cls_rec
    if keep_features:
        rec['F'] = F
    return rec

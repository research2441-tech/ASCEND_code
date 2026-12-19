"""Benign traffic, channel variability and scripted attack campaigns for one node.

A scenario is a set of per-step arrays; the emulator turns them into energy, a
supply-current trace and radio-event counters under the actions a policy picks.
"""
import numpy as np

# step length [s], evaluation stride [steps], window [steps]
STEP = {'nrf52840': 1.0, 'stm32wl': 15.0}
ATTACKS = ('none', 'dos', 'replay', 'jam')
# attack intensity per class and level (low, medium, high)
#   dos:    forced radio wake-ups per second (BLE) / fraction of RX windows hit (LoRa)
#   replay: replayed frames per second (BLE) / fraction of RX windows hit (LoRa)
#   jam:    fraction of the node's transmissions that the jammer targets
INTENSITY = {
    'nrf52840': {'dos': (0.5, 2.0, 8.0), 'replay': (0.5, 2.0, 8.0), 'jam': (0.4, 0.7, 0.95)},
    'stm32wl': {'dos': (0.3, 0.6, 1.0), 'replay': (0.3, 0.6, 1.0), 'jam': (0.4, 0.7, 0.95)},
}


def _episodes(rng, n_steps, n_ep, dur, gap_min, start_after=0):
    """Non-overlapping episodes [s, e) with at least gap_min steps between them."""
    out, tries = [], 0
    while len(out) < n_ep and tries < 10000:
        tries += 1
        s = int(rng.integers(start_after, n_steps - dur))
        if all(s + dur + gap_min <= a or s >= b + gap_min for a, b in out):
            out.append((s, s + dur))
    return sorted(out)


def make_scenario(platform, hours, seed, attacks=True, n_rep=2):
    rng = np.random.default_rng(seed)
    dt = STEP[platform]
    n = int(hours * 3600 / dt)
    t = np.arange(n) * dt
    ble = platform == 'nrf52840'

    # ---------------- reports: (count, bytes, sensitivity) per step
    # sensitivity 1 = routine vitals, 2 = ECG snippet / clinical summary / alarm with identifiers
    rep_routine = np.zeros(n, int)
    rep_sens2 = np.zeros(n, int)
    if ble:
        per, per2, size1, size2, alarm_rate = 1.0, 4.0, 16, 64, 1 / 600.0
    else:
        per, per2, size1, size2, alarm_rate = 60.0, 300.0, 12, 32, 1 / 1800.0
    ph = rng.uniform(0, per)
    rep_routine[((t + ph) % per) < dt] = 1
    ph2 = rng.uniform(0, per2)
    rep_sens2[((t + ph2) % per2) < dt] = 1

    # clinical episodes: alarm rate x30 for 5-15 min, ~3 per day (benign variability)
    clin = np.zeros(n, bool)
    for s, e in _episodes(rng, n, max(1, int(round(3 * hours / 24))), int(rng.uniform(300, 900) / dt), int(600 / dt)):
        clin[s:e] = True
    lam_alarm = np.where(clin, alarm_rate * 30, alarm_rate) * dt
    alarms = rng.poisson(lam_alarm)

    # ---------------- legitimate downlinks (commands, phone sync, update checks)
    legit_dl = rng.poisson((1 / 120.0 if ble else 1 / 3600.0) * dt, n)
    sync = np.zeros(n, bool)
    if ble:  # phone app sync bursts: 20-60 s at 1-2 frames/s, ~1 per hour
        for s, e in _episodes(rng, n, max(1, int(hours)), int(rng.uniform(20, 60)), 600):
            sync[s:e] = True
        legit_dl += rng.poisson(np.where(sync, 1.5, 0.0) * dt)
    ota = np.zeros(n, bool)  # update check: one 60 s (BLE) / 10 s class-C window (LoRa) every ~6 h
    k = 0
    while True:
        s = int((k * 6 * 3600 + rng.uniform(0, 3600)) / dt)
        if s >= n:
            break
        ota[s:s + max(1, int((60 if ble else 15) / dt))] = True
        k += 1

    # ---------------- channel: path loss with AR(1) shadowing + blockage episodes
    pl0 = 82.0 if ble else 135.0          # median path loss [dB]
    rho = np.exp(-dt / (60.0 if ble else 600.0))
    sh = np.zeros(n)
    w = rng.normal(0, 1, n)
    for i in range(1, n):
        sh[i] = rho * sh[i - 1] + np.sqrt(1 - rho ** 2) * 4.0 * w[i]
    block = np.zeros(n)
    for s, e in _episodes(rng, n, max(1, int(round(4 * hours / 24))), int(rng.uniform(120, 600) / dt), int(900 / dt)):
        block[s:e] = rng.uniform(8, 14)
    pl = pl0 + sh + block

    # ---------------- slow drifts (temperature leakage, supply droop)
    drift_sleep = 1 + 0.3 * np.sin(2 * np.pi * (t / 86400.0 + rng.uniform()))
    drift_gain = 1 + 0.02 * np.sin(2 * np.pi * (t / 43200.0 + rng.uniform()))

    # ---------------- attack campaign: 3 classes x 3 intensities x n_rep
    att = np.zeros(n, int)       # index into ATTACKS
    att_lvl = np.zeros(n, int)   # 0, 1, 2
    att_int = np.zeros(n)
    episodes = []
    if attacks:
        dur = int((600 if ble else 2700) / dt)
        gap = int((1200 if ble else 3600) / dt)
        combos = [(c, l) for c in (1, 2, 3) for l in (0, 1, 2)] * n_rep
        rng.shuffle(combos)
        eps = _episodes(rng, n, len(combos), dur, gap, start_after=int(1800 / dt))
        for (c, l), (s, e) in zip(combos, eps):
            att[s:e] = c
            att_lvl[s:e] = l
            att_int[s:e] = INTENSITY[platform][ATTACKS[c]][l]
            episodes.append(dict(cls=ATTACKS[c], lvl=int(l), s=int(s), e=int(e)))
    return dict(platform=platform, dt=dt, n=n, t=t, rep_routine=rep_routine, rep_sens2=rep_sens2,
                alarms=alarms, clin=clin, legit_dl=legit_dl, sync=sync, ota=ota, pl=pl,
                drift_sleep=drift_sleep, drift_gain=drift_gain, att=att, att_lvl=att_lvl,
                att_int=att_int, episodes=episodes, size1=size1, size2=size2, seed=seed)

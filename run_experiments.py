"""Train the detectors, run every policy in closed loop and evaluate detectors open loop.

usage: python run_experiments.py <platform> <seed>
writes out/<platform>_seed<seed>.pkl
"""
import os, sys, pickle, time
import numpy as np
from platforms import load_crypto_model, PLATFORMS, VDD
from scenario import make_scenario
from sim import simulate, Explorer, AEDetector, ThresholdDetector, Oracle
from controller import make_fixed, Ascend
from detector import FEATS, windows, Scaler, train_ae, Alarm, CounterThreshold, W, STRIDE, gate_stat, calib_fit, apply_calib

HOURS = {'nrf52840': (8, 4, 24), 'stm32wl': (48, 24, 72)}
if os.environ.get('ASCEND_QUICK'):
    HOURS = {'nrf52840': (1, 0.5, 4), 'stm32wl': (8, 4, 24)}
HOLD = {'nrf52840': 300, 'stm32wl': 240}
CLEAR = 15            # evaluations below tau_lo before the threat estimate is cleared
ALPHA = 0.002         # benign exceedance level for the alarm threshold
GATE_Q = 0.8          # the autoencoder runs only when the screen exceeds its benign 80th percentile
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')


def conformal_quantile(scores, alpha):
    s = np.sort(scores)
    k = int(np.ceil((len(s) + 1) * (1 - alpha))) - 1
    return float(s[min(k, len(s) - 1)])


def ae_scores(ae, scaler, Fw, idx):
    return np.array([ae.score(scaler(fw[:, idx])) for fw in Fw])


def run_alarm(scores, hi, lo, h=CLEAR):
    al = Alarm(hi, lo, k=2, h=h)
    return np.array([al.update(s) for s in scores], bool)


def detection_metrics(sc, ends, pred):
    att = sc['att'] > 0
    lab = np.array([att[e - W + 1:e + 1].mean() >= 0.5 for e in ends])
    tp = np.sum(pred & lab); fp = np.sum(pred & ~lab); fn = np.sum(~pred & lab)
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    dt = sc['dt']
    delays, per_cls = [], {}
    for ep in sc['episodes']:
        sel = (ends >= ep['s']) & (ends < ep['e'])
        hit = np.where(pred[sel])[0]
        d = (ends[sel][hit[0]] - ep['s'] + 1) * dt if len(hit) else np.nan
        delays.append(d)
        per_cls.setdefault(ep['cls'], []).append(d)
    # false alarms: rising edges whose window lies outside every episode (plus a clearing margin)
    busy = np.zeros(sc['n'], bool)
    for ep in sc['episodes']:
        busy[ep['s']:min(sc['n'], ep['e'] + CLEAR * STRIDE + W)] = True
    rise = np.where(pred[1:] & ~pred[:-1])[0] + 1
    fa = sum(1 for r in rise if not busy[ends[r]])
    benign_h = (~busy).sum() * dt / 3600.0
    return dict(precision=float(prec), recall=float(rec), f1=float(f1), delays=delays,
                det_rate=float(np.mean(~np.isnan(delays))) if delays else np.nan,
                per_cls={k: v for k, v in per_cls.items()}, fa_per_h=fa / max(benign_h, 1e-9))


def policy_metrics(platform, sc, r, r0):
    dt, p = sc['dt'], PLATFORMS[platform]
    att = sc['att'] > 0
    busy = np.zeros(sc['n'], bool)
    for ep in sc['episodes']:
        busy[ep['s']:min(sc['n'], ep['e'] + int(900 / dt))] = True   # 15 min recovery margin
    ben = ~busy
    I = lambda m: r['e'][m].sum() / VDD / (dt * max(m.sum(), 1))
    i_ben = I(ben)
    eps = []
    for ep in sc['episodes']:
        m = np.zeros(sc['n'], bool); m[ep['s']:ep['e']] = True
        i_ep = I(m)
        i_tw = r0['e'][m].sum() / VDD / (dt * m.sum())
        eps.append(dict(cls=ep['cls'], lvl=ep['lvl'], i=i_ep, i_twin=i_tw, loss=1 - i_tw / i_ep,
                        deliv=r['delivered'][m].sum() / max(r['sent'][m].sum(), 1),
                        under=r['under'][m].sum() / max(r['msgs'][m].sum(), 1)))
    sec = sum(r['sec_' + k] for k in ('crypto', 'bytes', 'rekey', 'verify'))
    life = lambda i: p['battery_mAh'] * 3.6 / i / 86400.0
    return dict(
        i_benign=i_ben, i_all=I(np.ones(sc['n'], bool)), life_benign_d=life(i_ben),
        sec_benign_uJ_per_msg=sec[ben].sum() / max(r['msgs'][ben].sum(), 1) * 1e6,
        sec_attack_uJ_per_msg=sec[att].sum() / max(r['msgs'][att].sum(), 1) * 1e6,
        sec_share_benign=sec[ben].sum() / r['e'][ben].sum(),
        i_twin_all=r0['e'].sum() / VDD / (dt * sc['n']),
        sec_twin_uJ_per_msg=sum(r0['sec_' + k] for k in ('crypto', 'bytes', 'rekey', 'verify')).sum() / max(r0['msgs'].sum(), 1) * 1e6,
        sec_twin_parts={k: r0['sec_' + k].sum() / max(r0['msgs'].sum(), 1) * 1e6 for k in ('crypto', 'bytes', 'rekey', 'verify')},
        deliv_twin=r0['delivered'].sum() / max(r0['sent'].sum(), 1),
        under_twin=r0['under'].sum() / max(r0['msgs'].sum(), 1),
        sec_parts_benign={k: r['sec_' + k][ben].sum() / max(r['msgs'][ben].sum(), 1) * 1e6
                          for k in ('crypto', 'bytes', 'rekey', 'verify')},
        e_per_delivered_benign_uJ=r['e'][ben].sum() / max(r['delivered'][ben].sum(), 1) * 1e6,
        deliv_benign=r['delivered'][ben].sum() / max(r['sent'][ben].sum(), 1),
        deliv_attack=r['delivered'][att].sum() / max(r['sent'][att].sum(), 1),
        under_attack=r['under'][att].sum() / max(r['msgs'][att].sum(), 1),
        under_benign=r['under'][ben].sum() / max(r['msgs'][ben].sum(), 1),
        alarm_lat_mean=float(np.mean(r['alarm_lat'])) if len(r['alarm_lat']) else np.nan,
        alarm_lat_p95=float(np.percentile(r['alarm_lat'], 95)) if len(r['alarm_lat']) else np.nan,
        dl_delay_mean=float(np.mean(r['dl_delay'])) if len(r['dl_delay']) else np.nan,
        episodes=eps,
        share_limiter=float(r['limiter'].mean()), share_strict=float(r['strict'].mean()),
        link_hist=np.bincount(r['link'].astype(int), minlength=4).tolist())


def main(platform, seed):
    t0 = time.time()
    cm = load_crypto_model()
    h_tr, h_cal, h_te = HOURS[platform]
    base = 1000 * (seed + 1) + (0 if platform == 'nrf52840' else 500)
    # ---------------- benign training and calibration data under exploration
    sc_tr = make_scenario(platform, h_tr, base + 1, attacks=False)
    sc_cal = make_scenario(platform, h_cal, base + 2, attacks=False)
    F_tr = simulate(platform, sc_tr, Explorer(platform, np.random.default_rng(base + 11), HOLD[platform]), cm,
                    base + 21, keep_features=True)['F']
    F_cal = simulate(platform, sc_cal, Explorer(platform, np.random.default_rng(base + 12), HOLD[platform]), cm,
                     base + 22, keep_features=True)['F']
    ab = calib_fit(F_tr)
    Fw_tr, _ = windows(apply_calib(F_tr, ab))
    Fw_cal, _ = windows(apply_calib(F_cal, ab))
    ref_mu, ref_sd = F_tr.mean(0), F_tr.std(0) + 0.05
    dets = {}
    for name, idx in FEATS.items():
        sca = Scaler().fit(Fw_tr[:, :, idx])
        ae, n_par = train_ae(sca(Fw_tr[:, :, idx]), seed=base + 31)
        cal = ae_scores(ae, sca, Fw_cal, idx)
        gcal = np.array([gate_stat(sca(fw[:, idx])) for fw in Fw_cal])
        dets[name] = dict(ae=ae, sca=sca, idx=idx, cal=cal, hi=conformal_quantile(cal, ALPHA),
                          lo=float(np.quantile(cal, 0.95)), n_params=n_par, macs=ae.macs(len(idx)),
                          gate=float(np.quantile(gcal, GATE_Q)))
    ct = CounterThreshold().fit(Fw_cal, ALPHA)
    t_train = time.time() - t0

    # ---------------- test scenario with the scripted campaign
    sc = make_scenario(platform, h_te, base + 3, attacks=True, n_rep=2)
    sc_twin = make_scenario(platform, h_te, base + 3, attacks=False, n_rep=2)   # same benign world, no attacks
    assert np.allclose(sc_twin['pl'], sc['pl'])
    sc_twin['episodes'] = sc['episodes']
    infer = lambda d: 0.0
    mk_ae = lambda d: AEDetector(dets[d]['ae'], dets[d]['sca'], dets[d]['idx'], dets[d]['hi'], dets[d]['lo'],
                                 ref_mu, ref_sd, CLEAR, gate_th=dets[d]['gate'], ae_cycles=1.5 * dets[d]['macs'], ab=ab)
    pols = dict(make_fixed(platform))
    pols['Threshold IDS'] = (Ascend(platform, cm, monitor='sw', infer_cycles=400 / STRIDE, name='Threshold IDS'),
                             lambda: ThresholdDetector(ct, CLEAR))
    pols['ASCEND'] = (Ascend(platform, cm, monitor='trace', infer_cycles=infer('trace+cnt')), lambda: mk_ae('trace+cnt'))
    pols['ASCEND (SW estimate)'] = (Ascend(platform, cm, monitor='sw', infer_cycles=infer('sw+cnt')), lambda: mk_ae('sw+cnt'))
    pols['ASCEND (AES menu)'] = (Ascend(platform, cm, menu=('aes-ccm-hw', 'aes256-ccm-hw'), monitor='trace',
                                        infer_cycles=infer('trace+cnt')), lambda: mk_ae('trace+cnt'))
    pols['ASCEND (fixed link)'] = (Ascend(platform, cm, adapt_link=False, monitor='trace',
                                          infer_cycles=infer('trace+cnt')), lambda: mk_ae('trace+cnt'))
    pols['ASCEND (oracle)'] = (Ascend(platform, cm, monitor='none'), 'oracle')
    res = {}
    keep = {}
    for name, pol in pols.items():
        if isinstance(pol, tuple):
            ctrl, mkdet = pol
            if mkdet == 'oracle':
                r = simulate(platform, sc, ctrl, cm, base + 41, detector=Oracle(sc), hold=False)
                r0 = simulate(platform, sc_twin, ctrl, cm, base + 41, detector=Oracle(sc_twin), hold=False)
            else:
                r = simulate(platform, sc, ctrl, cm, base + 41, detector=mkdet())
                r0 = simulate(platform, sc_twin, ctrl, cm, base + 41, detector=mkdet())
        else:
            r = simulate(platform, sc, pol, cm, base + 41)
            r0 = simulate(platform, sc_twin, pol, cm, base + 41)
        m = policy_metrics(platform, sc, r, r0)
        m['gate_open'] = r['gate_open']
        if name.startswith('ASCEND') or name == 'Threshold IDS':
            ends0 = np.arange(W - 1, sc['n'], STRIDE)
            m['twin_alarm_rises_per_h'] = float(np.sum(np.diff(r0['threat'][ends0].astype(int)) > 0) / (sc['n'] * sc['dt'] / 3600))
        ends = np.arange(W - 1, sc['n'], STRIDE)
        if name.startswith('ASCEND') or name == 'Threshold IDS':
            m['closed_det'] = detection_metrics(sc, ends, r['threat'][ends] > 0)
        res[name] = m
        if seed == 0 and name in ('ASCEND', 'Fixed Ascon', 'Threshold IDS'):
            keep[name] = dict(e=r['e'].astype(np.float32), threat=r['threat'].astype(np.int8),
                              score=r['score'].astype(np.float32), link=r['link'].astype(np.int8),
                              limiter=r['limiter'].astype(np.int8))

    # ---------------- open-loop detector comparison on one recorded campaign
    rec = simulate(platform, sc, make_fixed(platform)['Fixed Ascon'], cm, base + 41, keep_features=True)
    Fte = apply_calib(rec['F'], ab)
    Fw_te, ends = windows(Fte)
    # per-window labels and alarms kept for depletion-only scoring
    lab_cls = np.array([int(np.bincount(sc['att'][e - W + 1:e + 1], minlength=4).argmax()) for e in ends])
    ol = {}
    for name, d in dets.items():
        s = ae_scores(d['ae'], d['sca'], Fw_te, d['idx'])
        pr_ = run_alarm(s, d['hi'], d['lo'])
        ol['AE ' + name] = dict(det=detection_metrics(sc, ends, pr_), pred=np.packbits(pr_))
        if name == 'trace+cnt':
            g = np.array([gate_stat(d['sca'](fw[:, d['idx']])) for fw in Fw_te])
            sg = np.where(g > d['gate'], s, 0.0)
            ol['AE trace+cnt (gated)'] = dict(det=detection_metrics(sc, ends, run_alarm(sg, d['hi'], d['lo'])),
                                             gate_open=float(np.mean(g > d['gate'])))
        if name == 'trace+cnt':
            sweep = {}
            for a in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02):
                hi = conformal_quantile(d['cal'], a)
                sweep[a] = detection_metrics(sc, ends, run_alarm(s, hi, d['lo']))
            ol['AE trace+cnt']['sweep'] = sweep
            ol['AE trace+cnt']['cal_q'] = np.quantile(d['cal'], [0.5, 0.95, 0.99, 0.998]).tolist()
            ol['AE trace+cnt']['test_scores'] = s.astype(np.float32) if seed == 0 else None
    cs = np.array([ct.score(fw)[0] for fw in Fw_te])
    pr_ = run_alarm(cs, 1.0, 0.7)
    ol['Threshold IDS'] = dict(det=detection_metrics(sc, ends, pr_), pred=np.packbits(pr_))
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM
    idx = FEATS['trace+cnt']
    sca = dets['trace+cnt']['sca']
    flat = lambda Fw: sca(Fw[:, :, idx]).reshape(len(Fw), -1)
    rng = np.random.default_rng(base + 51)
    sub = rng.choice(len(Fw_tr), min(4000, len(Fw_tr)), replace=False)
    for nm, mdl in (('Isolation Forest', IsolationForest(n_estimators=200, random_state=base)),
                    ('One-class SVM', OneClassSVM(nu=0.01, gamma='scale'))):
        mdl.fit(flat(Fw_tr[sub]))
        cal = -mdl.decision_function(flat(Fw_cal))
        te = -mdl.decision_function(flat(Fw_te))
        pr_ = run_alarm(te, conformal_quantile(cal, ALPHA), float(np.quantile(cal, 0.95)))
        ol[nm] = dict(det=detection_metrics(sc, ends, pr_), pred=np.packbits(pr_))
    info = dict(platform=platform, seed=seed, t_train=t_train, t_total=time.time() - t0, ab=ab.tolist(),
                lab_cls=lab_cls.astype(np.int8), n_win=len(ends),
                n_params={k: v['n_params'] for k, v in dets.items()}, macs={k: v['macs'] for k, v in dets.items()},
                episodes=sc['episodes'], n=sc['n'], dt=sc['dt'],
                att=sc['att'].astype(np.int8) if seed == 0 else None,
                pl=sc['pl'].astype(np.float32) if seed == 0 else None)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f'{platform}_seed{seed}.pkl'), 'wb') as f:
        pickle.dump(dict(info=info, closed=res, open=ol, keep=keep), f)
    print(platform, seed, 'done in', round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))

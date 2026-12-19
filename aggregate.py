"""Collect out/<platform>_seed<k>.pkl into out/results_summary.json (means, 95% t-intervals, paired tests)."""
import glob, json, os, pickle
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
PLATS = ('nrf52840', 'stm32wl')
CLS = ('dos', 'replay', 'jam')


def ci(x):
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    if len(x) == 0:
        return [float('nan')] * 4
    m = x.mean()
    if len(x) < 2:
        return [m, m, m, 0.0]
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(m), float(m - h), float(m + h), float(x.std(ddof=1))]


def holm(ps):
    keys = list(ps)
    order = sorted(keys, key=lambda k: ps[k])
    out, run = {}, 0.0
    m = len(keys)
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def main():
    S = {'platforms': {}}
    for pl in PLATS:
        files = sorted(glob.glob(os.path.join(OUT, f'{pl}_seed[0-9].pkl')))
        files = [f for f in files if not f.endswith(('seed8.pkl', 'seed9.pkl'))]
        R = [pickle.load(open(f, 'rb')) for f in files]
        seeds = [r['info']['seed'] for r in R]
        pols = list(R[0]['closed'])
        P = {}
        ep_loss = {}
        for p in pols:
            ms = [r['closed'][p] for r in R]
            d = {}
            for k in ('i_twin_all', 'i_all', 'sec_twin_uJ_per_msg', 'deliv_twin', 'deliv_attack', 'under_attack', 'under_twin',
                      'alarm_lat_mean', 'alarm_lat_p95', 'dl_delay_mean', 'sec_share_benign', 'e_per_delivered_benign_uJ'):
                d[k] = ci([m[k] for m in ms])
            d['i_twin_uA'] = ci([m['i_twin_all'] * 1e6 for m in ms])
            d['sec_parts'] = {k: ci([m['sec_twin_parts'][k] for m in ms]) for k in ('crypto', 'bytes', 'rekey', 'verify')}
            d['loss'] = {c: ci([np.mean([e['loss'] for e in m['episodes'] if e['cls'] == c]) for m in ms]) for c in CLS}
            d['loss_lvl'] = {c: [ci([np.mean([e['loss'] for e in m['episodes'] if e['cls'] == c and e['lvl'] == l])
                                     for m in ms]) for l in (0, 1, 2)] for c in CLS}
            d['loss_depl'] = ci([np.mean([e['loss'] for e in m['episodes'] if e['cls'] in ('dos', 'replay')]) for m in ms])
            d['loss_depl_max'] = ci([np.max([e['loss'] for e in m['episodes'] if e['cls'] in ('dos', 'replay')]) for m in ms])
            d['deliv_cls'] = {c: ci([np.mean([e['deliv'] for e in m['episodes'] if e['cls'] == c]) for m in ms]) for c in CLS}
            d['under_cls'] = {c: ci([np.mean([e['under'] for e in m['episodes'] if e['cls'] == c]) for m in ms]) for c in CLS}
            ep_loss[p] = np.concatenate([[e['loss'] for e in m['episodes']] for m in ms])
            if 'closed_det' in ms[0]:
                cd = [m['closed_det'] for m in ms]
                d['det'] = dict(f1=ci([c['f1'] for c in cd]), precision=ci([c['precision'] for c in cd]),
                                recall=ci([c['recall'] for c in cd]), fa_h=ci([c['fa_per_h'] for c in cd]),
                                det_rate=ci([c['det_rate'] for c in cd]),
                                delay={k: ci([np.nanmean(c['per_cls'][k]) if np.any(~np.isnan(c['per_cls'][k])) else np.nan
                                              for c in cd]) for k in CLS},
                                rate={k: ci([np.mean(~np.isnan(c['per_cls'][k])) for c in cd]) for k in CLS},
                                delay_all=ci([np.nanmean(c['delays']) for c in cd]),
                                delay_depl=ci([np.nanmean(c['per_cls']['dos'] + c['per_cls']['replay']) for c in cd]),
                                twin_fa_h=ci([m.get('twin_alarm_rises_per_h', np.nan) for m in ms]),
                                gate=ci([m.get('gate_open', np.nan) for m in ms]))
            d['life_days'] = ci([R[0]['info'] and (2600.0 if pl == 'stm32wl' else 230.0) * 3.6 / m['i_twin_all'] / 86400 for m in ms])
            d['link_hist'] = np.mean([m['link_hist'] for m in ms], axis=0).tolist()
            d['share_limiter'] = ci([m['share_limiter'] for m in ms])
            d['per_seed'] = [dict(i=m['i_twin_all'] * 1e6, sec=m['sec_twin_uJ_per_msg'],
                                  depl=float(np.mean([e['loss'] for e in m['episodes'] if e['cls'] in ('dos', 'replay')])))
                             for m in ms]
            P[p] = d
        # paired episode-level tests of ASCEND against every other policy (Wilcoxon, Holm)
        T = {}
        ps = {}
        for p in pols:
            if p == 'ASCEND':
                continue
            a, b = ep_loss['ASCEND'], ep_loss[p]
            diff = a - b
            if np.allclose(diff, 0):
                ps[p] = 1.0
            else:
                ps[p] = float(stats.wilcoxon(a, b).pvalue)
            T[p] = dict(median_diff=float(np.median(diff)), frac_lower=float(np.mean(diff < 0)), n=int(len(diff)))
        hp = holm(ps)
        for p in T:
            T[p]['p'] = ps[p]; T[p]['p_holm'] = hp[p]
        # open-loop detectors
        O = {}
        for name in R[0]['open']:
            dd = [r['open'][name]['det'] for r in R]
            O[name] = dict(f1=ci([x['f1'] for x in dd]), precision=ci([x['precision'] for x in dd]),
                           recall=ci([x['recall'] for x in dd]), fa_h=ci([x['fa_per_h'] for x in dd]),
                           det_rate=ci([x['det_rate'] for x in dd]),
                           delay={k: ci([np.nanmean(x['per_cls'][k]) if np.any(~np.isnan(x['per_cls'][k])) else np.nan
                                         for x in dd]) for k in CLS},
                           rate={k: ci([np.mean(~np.isnan(x['per_cls'][k])) for x in dd]) for k in CLS})
            if 'pred' in R[0]['open'][name]:
                f1d, recs = [], {1: [], 2: [], 3: []}
                for r in R:
                    n = r['info']['n_win']
                    pr = np.unpackbits(r['open'][name]['pred'])[:n].astype(bool)
                    lc = r['info']['lab_cls'][:n]
                    keep = lc != 3
                    lab = lc[keep] > 0
                    p_ = pr[keep]
                    tp, fp, fn = np.sum(p_ & lab), np.sum(p_ & ~lab), np.sum(~p_ & lab)
                    f1d.append(2 * tp / max(2 * tp + fp + fn, 1))
                    for c in (1, 2, 3):
                        recs[c].append(np.mean(pr[lc == c]) if np.any(lc == c) else np.nan)
                O[name]['f1_depl'] = ci(f1d)
                O[name]['win_recall'] = {CLS[c - 1]: ci(recs[c]) for c in (1, 2, 3)}
            if name == 'AE trace+cnt (gated)':
                O[name]['gate_open'] = ci([r['open'][name]['gate_open'] for r in R])
        sw = {}
        for a in R[0]['open']['AE trace+cnt']['sweep']:
            xs = [r['open']['AE trace+cnt']['sweep'][a] for r in R]
            sw[str(a)] = dict(f1=ci([x['f1'] for x in xs]), fa_h=ci([x['fa_per_h'] for x in xs]),
                              delay=ci([np.nanmean(x['delays']) for x in xs]), det=ci([x['det_rate'] for x in xs]))
        info = R[0]['info']
        S['platforms'][pl] = dict(seeds=seeds, closed=P, tests=T, open=O, sweep=sw,
                                  n_params=info['n_params'], macs=info['macs'], n_episodes=len(info['episodes']),
                                  hours=info['n'] * info['dt'] / 3600, dt=info['dt'],
                                  t_total=ci([r['info']['t_total'] for r in R]))
    json.dump(S, open(os.path.join(OUT, 'results_summary.json'), 'w'), indent=1, default=float)
    print('written', [(pl, S['platforms'][pl]['seeds']) for pl in S['platforms']])


if __name__ == '__main__':
    main()

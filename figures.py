"""Result figures (grayscale) from out/results_summary.json and the seed-0 traces."""
import json, os, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'figures')
_SUM = os.path.join(HERE, 'out', 'results_summary.json')
S = json.load(open(_SUM if os.path.exists(_SUM) else os.path.join(HERE, 'results_summary.json')))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'legend.frameon': False})
PLN = {'nrf52840': 'nRF52840 (BLE)', 'stm32wl': 'STM32WL (LoRa)'}
GRAYS = ['#ffffff', '#c8c8c8', '#8c8c8c', '#3c3c3c', '#000000']
HATCH = ['', '///', '', '...', '']


def fig_loss():
    pols = ['Fixed Ascon', 'Fixed Ascon-80pq max', 'Threshold IDS', 'ASCEND', 'ASCEND (oracle)']
    labs = ['Fixed Ascon', 'Fixed Ascon-80pq (max)', 'Threshold IDS', 'ASCEND', 'ASCEND (oracle)']
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.9))
    for ax, pl in zip(axs, S['platforms']):
        C = S['platforms'][pl]['closed']
        groups = [('dos', 'Denial\nof sleep'), ('replay', 'Replay\nflood'), ('jam', 'Selective\njamming')]
        w = 0.15
        x = np.arange(3)
        for j, p in enumerate(pols):
            v = [100 * C[p]['loss'][c][0] for c, _ in groups]
            lo = [100 * (C[p]['loss'][c][0] - C[p]['loss'][c][1]) for c, _ in groups]
            ax.bar(x + (j - 2) * w, v, w, color=GRAYS[j], edgecolor='black', lw=0.6, hatch=HATCH[j], label=labs[j],
                   yerr=lo, error_kw=dict(lw=0.6, capsize=1.5))
        ax.axhline(0, color='black', lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([g[1] for g in groups])
        ax.set_ylabel('Battery-life loss under attack (%)')
        ax.set_title(PLN[pl], loc='left', fontsize=8)
        ax.margins(y=0.08)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, fontsize=6.8, loc='upper center', bbox_to_anchor=(0.5, 0.995), columnspacing=1.2, handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(OUT, 'fig_loss.png'), dpi=400)
    plt.close(fig)


def fig_sec():
    pols = ['Fixed AES-CCM (HW)', 'Fixed AES-CCM (SW)', 'Fixed Ascon', 'Fixed AES-256-CCM max', 'Fixed Ascon-80pq max',
            'ASCEND', 'ASCEND (AES menu)']
    labs = ['AES\nHW', 'AES\nSW', 'Ascon', 'AES-256\nmax', '80pq\nmax', 'ASCEND', 'ASCEND\n(AES)']
    parts = [('crypto', 'AEAD compute'), ('bytes', 'Tag + counter airtime'), ('rekey', 'Re-keying'), ('verify', 'Receive-side verify')]
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.9))
    for ax, pl in zip(axs, S['platforms']):
        C = S['platforms'][pl]['closed']
        scale = 1.0 if pl == 'nrf52840' else 1e-3
        x = np.arange(len(pols))
        bottom = np.zeros(len(pols))
        for j, (k, lab) in enumerate(parts):
            v = np.array([C[p]['sec_parts'][k][0] for p in pols]) * scale
            ax.bar(x, v, 0.62, bottom=bottom, color=['#ffffff', '#b4b4b4', '#5a5a5a', '#000000'][j], edgecolor='black',
                   lw=0.6, hatch=['', '', '', ''][j], label=lab)
            bottom += v
        ax.set_xticks(x)
        ax.set_xticklabels(labs, fontsize=6.3)
        ax.set_ylabel('Security energy per report (%s)' % ('µJ' if pl == 'nrf52840' else 'mJ'))
        ax.set_title(PLN[pl] + ', attack-free twin', loc='left', fontsize=8)
        ax.margins(y=0.1)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, fontsize=6.8, loc='upper center', bbox_to_anchor=(0.5, 0.995), columnspacing=1.4, handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(OUT, 'fig_sec.png'), dpi=400)
    plt.close(fig)


def fig_detect():
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6))
    ax = axs[0]
    marks = {'nrf52840': ('o', '-'), 'stm32wl': ('s', '--')}
    for pl in S['platforms']:
        sw = S['platforms'][pl]['sweep']
        al = sorted(sw, key=float)
        fa = [sw[a]['fa_h'][0] for a in al]
        f1 = [sw[a]['f1'][0] for a in al]
        mk, ls = marks[pl]
        ax.plot(fa, f1, ls, marker=mk, color='black', mfc='white', ms=4, lw=0.8, label=PLN[pl])
        offs = {('nrf52840', '0.0005'): (4, -11, 'left'), ('nrf52840', '0.02'): (-4, -11, 'right'),
                ('stm32wl', '0.0005'): (5, 4, 'left'), ('stm32wl', '0.02'): (5, -3, 'left')}
        for a, x_, y_ in zip(al, fa, f1):
            if a in ('0.0005', '0.02'):
                ox, oy, ha = offs[(pl, a)]
                ax.annotate('α=%s' % a, (x_, y_), textcoords='offset points', xytext=(ox, oy), ha=ha, fontsize=6)
    ax.set_xlabel('False alarms per benign hour')
    ax.set_ylabel('Window-level F1')
    ax.legend(fontsize=6.6, loc='lower right')
    ax.set_title('(a) Alarm level α (open loop, all windows)', loc='left', fontsize=8)
    ax.margins(x=0.12, y=0.12)
    ax = axs[1]
    dets = [('AE trace+cnt', 'AE (trace+counters)'), ('AE cnt', 'AE (counters)'), ('AE trace', 'AE (trace)'),
            ('Threshold IDS', 'Threshold IDS'), ('Isolation Forest', 'Isolation Forest'), ('One-class SVM', 'One-class SVM')]
    x = np.arange(2)
    w = 0.13
    for j, (k, lab) in enumerate(dets):
        v = [S['platforms'][pl]['open'][k]['f1_depl'][0] for pl in S['platforms']]
        e = [S['platforms'][pl]['open'][k]['f1_depl'][0] - S['platforms'][pl]['open'][k]['f1_depl'][1] for pl in S['platforms']]
        ax.bar(x + (j - 2.5) * w, v, w, color=['#ffffff', '#d8d8d8', '#a8a8a8', '#787878', '#484848', '#000000'][j],
               edgecolor='black', lw=0.6, hatch=['', '', '///', '', '', ''][j], label=lab, yerr=e,
               error_kw=dict(lw=0.6, capsize=1.5))
    ax.set_xticks(x)
    ax.set_xticklabels([PLN[p] for p in S['platforms']])
    ax.set_ylabel('F1, battery-depletion windows')
    ax.set_ylim(0, 1.62)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(ncol=3, fontsize=6.0, loc='upper center', columnspacing=0.8, handlelength=1.2)
    ax.set_title('(b) Detectors at α = 0.002 (open loop)', loc='left', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_detect.png'), dpi=400)
    plt.close(fig)


def fig_trace():
    R = pickle.load(open(os.path.join(HERE, 'out', 'nrf52840_seed0.pkl'), 'rb'))
    info, keep = R['info'], R['keep']
    eps = info['episodes']
    pick = [e for e in eps if e['cls'] == 'dos' and e['lvl'] == 2][:1] + [e for e in eps if e['cls'] == 'jam' and e['lvl'] == 2][:1]
    fig, axs = plt.subplots(3, len(pick), figsize=(7.16, 4.3), sharex='col')
    for c, ep in enumerate(pick):
        s0, s1 = max(ep['s'] - 300, 0), min(ep['e'] + 600, info['n'])
        t = (np.arange(s0, s1) - ep['s']) / 60.0
        k = 10
        sm = lambda v: np.convolve(v, np.ones(k) / k, mode='same')
        ax = axs[0, c]
        for name, ls, lw in (('Fixed Ascon', '--', 0.8), ('ASCEND', '-', 0.9)):
            ax.plot(t, sm(keep[name]['e'][s0:s1]) / 3.0 * 1e6, ls, color='black', lw=lw, label=name)
        ax.set_ylabel('Mean current (µA)')
        ax.axvspan(0, (ep['e'] - ep['s']) / 60, color='#e6e6e6', lw=0)
        ax.set_title(('(a) Denial of sleep, high' if ep['cls'] == 'dos' else '(b) Selective jamming, high'), loc='left', fontsize=8)
        if c == 0:
            ax.legend(fontsize=6.6, loc='upper right')
        ax = axs[1, c]
        sc = keep['ASCEND']['score'][s0:s1]
        idx = np.where(sc > 0)[0]
        ax.plot(t[idx], sc[idx], '.', color='black', ms=1.5)
        ax.set_yscale('log')
        ax.set_ylabel('AE score')
        ax.axvspan(0, (ep['e'] - ep['s']) / 60, color='#e6e6e6', lw=0)
        ax = axs[2, c]
        ax.step(t, keep['ASCEND']['threat'][s0:s1], where='post', color='black', lw=0.9, label='threat estimate')
        ax.step(t, keep['ASCEND']['limiter'][s0:s1] * 0.8 + 1.2, where='post', color='black', lw=0.8, ls='--', label='wake limiter')
        ax.step(t, keep['ASCEND']['link'][s0:s1] / 3.0 * 0.8 + 2.4, where='post', color='#707070', lw=0.8, label='link index')
        ax.set_yticks([0.4, 1.6, 2.8])
        ax.set_yticklabels(['threat', 'limiter', 'link'])
        ax.axvspan(0, (ep['e'] - ep['s']) / 60, color='#e6e6e6', lw=0)
        ax.set_xlabel('Time from attack onset (min)')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_trace.png'), dpi=400)
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    fig_loss(); fig_sec(); fig_detect(); fig_trace()
    print('figures written')


def fig_tradeoff():
    pols = ['Fixed AES-CCM (HW)', 'Fixed AES-CCM (SW)', 'Fixed Ascon', 'Fixed AES-256-CCM max', 'Fixed Ascon-80pq max',
            'Threshold IDS', 'ASCEND', 'ASCEND (AES menu)']
    short = ['AES HW', 'AES SW', 'Ascon', 'AES-256 max', '80pq max', 'Threshold', 'ASCEND', 'ASCEND (AES)']
    mk = ['s', 's', 'o', '^', '^', 'D', '*', 'P']
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.7))
    for ax, pl in zip(axs, S['platforms']):
        C = S['platforms'][pl]['closed']
        sc = 1.0 if pl == 'nrf52840' else 1e-3
        pts = []
        for p, lab, m in zip(pols, short, mk):
            x = 100 * C[p]['under_attack'][0]
            y = C[p]['sec_twin_uJ_per_msg'][0] * sc
            ax.plot(x, y, m, color='black', mfc='white' if 'Fixed' in p else 'black', ms=6 if m != '*' else 9)
            pts.append([x, y, lab])
        # merge labels of points that nearly coincide
        yr = max(q[1] for q in pts) - min(q[1] for q in pts)
        groups = []
        for x, y, lab in pts:
            for g in groups:
                if abs(g[0] - x) < 3 and abs(g[1] - y) < 0.06 * yr:
                    g[2].append(lab)
                    break
            else:
                groups.append([x, y, [lab]])
        for x, y, labs in groups:
            if any(l.startswith('ASCEND') for l in labs):
                ax.annotate(' / '.join(labs), (x, y), textcoords='offset points', xytext=(-4, 10), ha='center', va='bottom',
                            fontsize=6.2)
                continue
            ha, dx = ('right', -6) if x > 60 else ('left', 6)
            dy = -9 if labs == ['Threshold'] else -2
            ax.annotate(' / '.join(labs), (x, y), textcoords='offset points', xytext=(dx, dy), ha=ha, va='center', fontsize=6.2)
        ax.set_xlabel('Payloads under-protected during attacks (%)')
        ax.set_ylabel('Security energy per report (%s)' % ('µJ' if pl == 'nrf52840' else 'mJ'))
        ax.set_title(PLN[pl], loc='left', fontsize=8)
        ax.set_xlim(-8, 112)
        ax.margins(y=0.15)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_tradeoff.png'), dpi=400)
    plt.close(fig)


def fig_intensity():
    pols = [('Fixed Ascon', '--', 'o', 'white'), ('Threshold IDS', ':', 's', '#888888'), ('ASCEND', '-', '*', 'black'),
            ('ASCEND (oracle)', '-.', '^', 'white')]
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for ax, pl in zip(axs, S['platforms']):
        C = S['platforms'][pl]['closed']
        x = np.arange(3)
        for p, ls, m, fc in pols:
            y = [100 * np.mean([C[p]['loss_lvl']['dos'][l][0], C[p]['loss_lvl']['replay'][l][0]]) for l in range(3)]
            ax.plot(x, y, ls, marker=m, color='black', mfc=fc, ms=5 if m != '*' else 8, lw=0.9, label=p)
        ax.set_xticks(x)
        ax.set_xticklabels(['Low', 'Medium', 'High'])
        ax.set_xlabel('Attack intensity')
        ax.set_ylabel('Battery-life loss, DoS + replay (%)')
        ax.set_title(PLN[pl], loc='left', fontsize=8)
        ax.margins(x=0.08, y=0.1)
    axs[0].legend(fontsize=6.6, loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_intensity.png'), dpi=400)
    plt.close(fig)

"""Fig. 1: ASCEND architecture on the node (grayscale schematic)."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})


def box(ax, x, y, w, h, text, fc='white', lw=0.9, ls='-', fs=7.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.012',
                                fc=fc, ec='black', lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', linespacing=1.15)


def arrow(ax, p, q, text=None, off=(0, 0.012), ls='-', fs=6.6, ha='center', style='-|>', lw=0.9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, lw=lw, color='black', ls=ls,
                                 shrinkA=0, shrinkB=0))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha=ha, va='bottom', fontsize=fs)


def poly(ax, pts, ls='-', lw=0.9):
    xs, ys = zip(*pts[:-1])
    ax.plot(list(xs) + [pts[-2][0]], list(ys) + [pts[-2][1]], color='black', lw=lw, ls=ls)
    arrow(ax, pts[-2], pts[-1], ls=ls, lw=lw)


def main():
    os.makedirs(OUT, exist_ok=True)
    fig = plt.figure(figsize=(7.16, 3.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.add_patch(FancyBboxPatch((0.012, 0.03), 0.716, 0.94, boxstyle='round,pad=0.004,rounding_size=0.015',
                                fc='#f4f4f4', ec='black', lw=1.1))
    ax.text(0.03, 0.935, 'Medical IoT node (nRF52840 + BLE  |  STM32WL + LoRa)', fontsize=8, fontweight='bold', va='center')
    # data path
    box(ax, 0.03, 0.70, 0.10, 0.15, 'Sensors\n(vitals, ECG,\nalarms)', fs=7)
    box(ax, 0.155, 0.70, 0.11, 0.15, 'Payload\nsensitivity\n$s\\in\\{1,2\\}$', fs=7)
    box(ax, 0.29, 0.70, 0.19, 0.15, 'AEAD engine\nAscon-AEAD128 / -80pq\ntag 8 or 16 B\nre-key KDF', fc='#e0e0e0', fs=6.8)
    box(ax, 0.505, 0.70, 0.205, 0.15, 'Radio + MAC\nPHY or SF, TX power\nwake limiter\nreplay check', fc='#e0e0e0', fs=6.8)
    arrow(ax, (0.13, 0.775), (0.155, 0.775))
    arrow(ax, (0.265, 0.775), (0.29, 0.775))
    arrow(ax, (0.48, 0.775), (0.505, 0.775))
    # controller
    box(ax, 0.29, 0.43, 0.31, 0.16, 'Constrained controller\nmin predicted energy\ns.t. level $\\geq L^{\\mathrm{req}}(s,\\hat\\theta)$, '
        'delivery $\\geq\\rho$,\ncontainment', fs=6.8)
    arrow(ax, (0.385, 0.59), (0.385, 0.70))
    ax.text(0.378, 0.63, 'AEAD, tag,\nre-key', fontsize=6.3, ha='right', va='center')
    arrow(ax, (0.565, 0.59), (0.565, 0.70))
    ax.text(0.558, 0.63, 'link, limiter,\nstrict, batch', fontsize=6.3, ha='right', va='center')
    poly(ax, [(0.21, 0.70), (0.21, 0.51), (0.29, 0.51)])
    ax.text(0.216, 0.60, '$s$', fontsize=7)
    # monitoring path
    box(ax, 0.03, 0.08, 0.11, 0.17, 'Shunt + RC\nlow-pass +\n12-bit ADC', fs=7)
    box(ax, 0.165, 0.08, 0.135, 0.17, 'Step features\ncurrent stats,\nresidual,\ncounters', fs=7)
    box(ax, 0.325, 0.08, 0.09, 0.17, 'Screen\n(gate)', fs=7)
    box(ax, 0.45, 0.08, 0.115, 0.17, 'Temporal\nconv AE\n(one-class)', fc='#e0e0e0', fs=7)
    box(ax, 0.59, 0.08, 0.12, 0.17, 'Conformal\nalarm +\nattribution', fs=7)
    arrow(ax, (0.14, 0.165), (0.165, 0.165))
    arrow(ax, (0.30, 0.165), (0.325, 0.165))
    arrow(ax, (0.415, 0.165), (0.45, 0.165))
    ax.text(0.4325, 0.19, 'open', fontsize=6, ha='center', va='bottom')
    arrow(ax, (0.565, 0.165), (0.59, 0.165))
    poly(ax, [(0.675, 0.25), (0.675, 0.51), (0.60, 0.51)])
    ax.text(0.68, 0.40, '$\\hat\\theta$,\nclass', fontsize=6.5, ha='left', va='center')
    arrow(ax, (0.08, 0.70), (0.08, 0.25), ls='--')
    ax.text(0.088, 0.47, 'node supply\ncurrent $i(t)$', fontsize=6.5, ha='left', va='center')
    poly(ax, [(0.63, 0.70), (0.63, 0.33), (0.25, 0.33), (0.25, 0.25)], ls=':')
    ax.text(0.40, 0.343, 'radio-event counters', fontsize=6.4, ha='center', va='bottom')
    # outside
    box(ax, 0.80, 0.69, 0.185, 0.16, 'Gateway / phone\n(health service)', fs=7.2)
    box(ax, 0.80, 0.24, 0.185, 0.24, 'Attacker\ndenial of sleep\nreplay flood\nselective jamming', fc='#d0d0d0', ls='--', fs=7.2)
    arrow(ax, (0.71, 0.815), (0.80, 0.815))
    ax.text(0.765, 0.825, 'uplink', fontsize=6, ha='center', va='bottom')
    arrow(ax, (0.80, 0.735), (0.71, 0.735))
    ax.text(0.765, 0.725, 'ACK,\ncmds', fontsize=6, ha='center', va='top')
    poly(ax, [(0.94, 0.48), (0.94, 0.60), (0.70, 0.60), (0.70, 0.70)], ls='--')
    ax.text(0.93, 0.54, 'forced RX,\nreplays, jamming', fontsize=6.2, ha='right', va='center')
    fig.savefig(os.path.join(OUT, 'fig1_system.png'), dpi=400)
    plt.close(fig)


if __name__ == '__main__':
    main()

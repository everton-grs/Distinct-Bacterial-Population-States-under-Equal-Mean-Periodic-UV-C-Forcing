#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from dynamics_fast import simulate_metrics, estimate_period, simulate_trajectory

OUT = Path('output_08_representative_attractors')
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 16,
    'axes.labelsize': 18,
    'axes.titlesize': 17,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14,
})

delta = .0023697276
ks = .2874794282
ki = 1.6385720796
gamma = .3087329320
wb = .054590953
cases = [
    ('period-4', .60, 1.55, .30, .05),
    (r'positive-$\lambda_{\max}$', .60, 1.80, .30, .05),
    ('period-3 basin', .60, 2.10, .05, .002),
    (r'positive-$\lambda_{\max}$ basin', .60, 2.10, .05, .03),
]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

fig, axes = plt.subplots(2, 4, figsize=(12.2, 7.2), constrained_layout=True)
summary = []
panel_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)']
lower_ymax = [0.085, None, 0.06, 0.06]

for j, ((name, A, r, s0, x0), color) in enumerate(zip(cases, colors)):
    O = r * wb
    tt, ss, xx, psp, pxp, T = simulate_trajectory(delta, ks, ki, gamma, A, O, s0, x0, 900, 40, 300, 0)
    lle, mn, mi, ma, ps, px = simulate_metrics(delta, ks, ki, gamma, A, O, s0, x0, 900, 600, 360, 0, 200)
    p = estimate_period(ps, px, 2e-6, 32)
    np.savez_compressed(OUT/f'case_{j+1}.npz',tau=tt,s=ss,x=xx,s_strobe=psp,x_strobe=pxp,T=T)
    mask = tt >= tt[-1] - 20 * T

    top_pos = (0, j)
    ax = axes[top_pos]
    ax.plot(ss[mask], xx[mask], lw=1.1, color=color)
    ax.scatter(psp[-20:], pxp[-20:], s=28, zorder=3, color=color)
    ax.set_xlabel(r'$s$')
    if j == 0:
        ax.set_ylabel(r'$x$')
    ax.set_title(name, fontsize=12)
    ax.text(0.02, 0.97, panel_labels[j], transform=ax.transAxes, va='top', ha='left', fontsize=15, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.0))

    low_pos = (1, j)
    ax = axes[low_pos]
    n = np.arange(1, len(pxp) + 1)
    ax.plot(n, pxp, marker='o', ms=3.5, lw=0.9, color=color)
    ax.axhline(0, color='k', lw=1.6, ls='--', alpha=0.8)
    ax.set_xlabel('Poincare sample $n$')
    if j == 0:
        ax.set_ylabel(r'$x(nT_f)$')
    ymax = max(0.001, np.max(pxp))
    top = 1.18 * ymax
    if lower_ymax[j] is not None:
        top = max(top, lower_ymax[j])
    ax.set_ylim(-0.002, top)
    ax.text(0.02, 0.97, panel_labels[4 + j], transform=ax.transAxes, va='top', ha='left', fontsize=15, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.0))
    state_label = f'P{p}' if p else r'positive $\lambda_{\max}$'
    ax.text(
        0.18, 0.95,
        fr'$\lambda_{{\max}}={lle:.3g}$' + '\n' + state_label,
        transform=ax.transAxes,
        va='top', ha='left', fontsize=10,
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5),
    )
    summary.append((name, A, r, s0, x0, lle, p, mn))

fig.savefig(OUT / 'fig09_representative_attractors.png', dpi=450)
fig.savefig(OUT / 'fig09_representative_attractors.pdf')
plt.close(fig)

with open(OUT / 'representative_summary.csv', 'w') as f:
    f.write('case,A,Omega_over_OmegaBio,s0,x0,LLE,period,mean_x\n')
    for row in summary:
        f.write(','.join(map(str, row)) + '\n')

print('\n'.join(map(str, summary)))

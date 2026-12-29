#!/usr/bin/env python3
"""Reference dynamics for the unmodulated UV-C bacterial model.

Computes equilibria, Jacobian eigenvalues, characteristic time scales,
and generates a publication-style figure for the manuscript.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

OUTDIR = Path(__file__).resolve().parent / "output_02_unforced_reference"
OUTDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 13,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})

# Baseline dimensionless parameters used in the working manuscript.
delta = 0.0023697
kappa_s = 0.28748
kappa_i = 1.63857
gamma = 0.30873
q = delta + gamma


def growth(s):
    return s / (kappa_s + s + s**2 / kappa_i)


def growth_prime(s):
    den = kappa_s + s + s**2 / kappa_i
    return (kappa_s - s**2 / kappa_i) / den**2


# Non-washout equilibrium solves g(s*) = delta + gamma.
a = q / kappa_i
b = q - 1.0
c = q * kappa_s
roots = np.sort(np.roots([a, b, c]).real)
physical_roots = [r for r in roots if 0.0 < r < 1.0]
if len(physical_roots) != 1:
    raise RuntimeError(f"Expected one physical substrate equilibrium, found {physical_roots}")

s_star = float(physical_roots[0])
x_star = float(delta * (1.0 - s_star) / q)

J_star = np.array([
    [-delta - growth_prime(s_star) * x_star, -growth(s_star)],
    [ growth_prime(s_star) * x_star, 0.0],
])
eigs = np.linalg.eigvals(J_star)
# Stable-focus quantities.
alpha = float(np.mean(np.real(eigs)))
beta = float(np.max(np.abs(np.imag(eigs))))
relaxation_time = 1.0 / abs(alpha)
intrinsic_period = 2.0 * np.pi / beta

# Washout equilibrium and local eigenvalues.
g1 = growth(1.0)
washout_eigs = np.array([-delta, g1 - q])

# Reference forcing range used in the manuscript.
omega_min = 0.5 * 0.054590953
omega_max = 3.0 * 0.054590953
candidate_omega = 0.0859360501

summary = f"""Unforced/reference dynamics (A = 0)
-----------------------------------
delta = {delta:.7f}
kappa_S = {kappa_s:.5f}
kappa_I = {kappa_i:.5f}
gamma = {gamma:.5f}
q = delta + gamma = {q:.7f}

Quadratic roots of g(s)=q: {roots[0]:.9f}, {roots[1]:.9f}
Physical non-washout equilibrium:
  s* = {s_star:.9f}
  x* = {x_star:.9f}

Jacobian at non-washout equilibrium:
{J_star}
Eigenvalues: {eigs[0]:.9f}, {eigs[1]:.9f}
Classification: stable focus
Dimensionless damping/relaxation time 1/|Re(lambda)| = {relaxation_time:.6f}
Dimensionless intrinsic oscillation period 2*pi/|Im(lambda)| = {intrinsic_period:.6f}
Intrinsic angular frequency |Im(lambda)| = {beta:.9f}

Washout equilibrium (s,x)=(1,0):
  g(1) = {g1:.9f}
  eigenvalues = {washout_eigs[0]:.9f}, {washout_eigs[1]:.9f}
  classification = unstable (one positive eigenvalue)

Global map frequency range: Omega in [{omega_min}, {omega_max}]
Omega/omega_bio in [{omega_min/beta:.3f}, {omega_max/beta:.3f}]
Representative candidate Omega = {candidate_omega:.6f}
Omega/omega_bio = {candidate_omega/beta:.3f}
Forcing period at candidate Omega = {2*np.pi/candidate_omega:.6f}
"""
(OUTDIR / "reference_summary.txt").write_text(summary)
print(summary)


def rhs(tau, y):
    s, x = y
    gs = growth(s)
    return [delta * (1.0 - s) - gs * x,
            (gs - q) * x]

# Figure: growth curve + state-space relaxation.
fig, axes = plt.subplots(2, 1, figsize=(5.5, 8.2))

# (a) kinetic intersection.
s_grid = np.linspace(0.0, 1.0, 1200)
np.savetxt(OUTDIR/'growth.csv', np.c_[s_grid,growth(s_grid)], delimiter=',',header='s,g',comments='')
axes[0].plot(s_grid, growth(s_grid), lw=1.8, label=r"$g(s)$")
axes[0].axhline(q, ls="--", lw=1.2, label=r"$\delta+\gamma$")
axes[0].plot([s_star], [q], "o", ms=5)
axes[0].annotate(
    rf"$s^*={s_star:.3f}$",
    xy=(s_star, q), xytext=(0.27, q + 0.065),
    arrowprops=dict(arrowstyle="->", lw=1.0), fontsize=11,
)
axes[0].set_xlabel(r"$s$ (dimensionless)")
axes[0].set_ylabel(r"$g(s),\ q$ (dimensionless)")
axes[0].set_xlim(0, 1)
axes[0].set_ylim(bottom=0)
axes[0].legend(frameon=False, loc="best")
axes[0].text(0.02, 0.96, "(a)", transform=axes[0].transAxes,
             ha="left", va="top", fontweight="bold")

# (b) phase-plane relaxation from several admissible initial conditions.
initial_conditions = [
    (0.30, 0.05),
    (0.80, 0.015),
    (0.55, 0.030),
    (0.08, 0.025),
]
for y0 in initial_conditions:
    sol = solve_ivp(rhs, (0.0, 800.0), y0, method="DOP853",
                    rtol=1e-10, atol=1e-12, max_step=0.5,
                    dense_output=False)
    np.savetxt(OUTDIR/f'trajectory_{y0[0]}_{y0[1]}.csv', np.c_[sol.t,sol.y.T],delimiter=',',header='tau,s,x',comments='')
    axes[1].plot(sol.y[0], sol.y[1], lw=1.2)
# Mark the equilibria only; trajectory endpoints are not marked.
axes[1].plot([s_star], [x_star], marker="o", ms=6, color="k",
             linestyle="None", label="stable equilibrium")
axes[1].plot([1.0], [0.0], marker="x", ms=7, mew=1.4, color="k",
             linestyle="None", label="unstable washout equilibrium")
axes[1].legend(frameon=False, fontsize=11, loc="upper right")
axes[1].set_xlabel(r"$s$ (dimensionless)")
axes[1].set_ylabel(r"$x$ (dimensionless)")
axes[1].set_xlim(0, 1.02)
axes[1].set_ylim(bottom=-0.002)
axes[1].text(0.02, 0.96, "(b)", transform=axes[1].transAxes,
             ha="left", va="top", fontweight="bold")

fig.tight_layout()
fig.savefig(OUTDIR / "fig_reference_dynamics.png", dpi=600, bbox_inches="tight")
fig.savefig(OUTDIR / "fig_reference_dynamics.pdf", bbox_inches="tight")
plt.close(fig)

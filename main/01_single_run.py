"""
01_single_run.py

First numerical diagnostic for the dimensionless UV-C-forced bacterial model.
The script:
  1) integrates the model after a long transient;
  2) computes the largest Lyapunov exponent from the variational equations;
  3) builds a stroboscopic Poincare section;
  4) saves a 4-panel diagnostic figure and CSV data.

Dependencies:
    numpy
    scipy
    matplotlib

Run:
    python 01_single_run.py

IMPORTANT:
The parameter set below is a COMPUTATIONAL SEED for verifying that the code
can access a dynamically rich regime. It is not yet an experimentally fitted
parameter set.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# -----------------------------------------------------------------------------
# 1. Model parameters
# -----------------------------------------------------------------------------
PARAMS = {
    "delta": 0.0023697276,
    "kappa_s": 0.2874794282,
    "kappa_i": 1.6385720796,
    "gamma": 0.3087329320,
    "A": 0.84469079,
    "Omega": 0.0859360501,
}

Y0 = np.array([0.30, 0.05], dtype=float)  # [dimensionless substrate, biomass]

# Numerical settings, expressed relative to the forcing period.
N_TRANSIENT_PERIODS = 80
N_ANALYSIS_PERIODS = 120
SAMPLES_PER_PERIOD = 400
RTOL = 1e-10
ATOL = 1e-12

OUTDIR = Path("output_01_single_run")
OUTDIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 13,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
})


def growth(s, kappa_s, kappa_i):
    """Dimensionless Andrews/Haldane growth law."""
    return s / (kappa_s + s + s * s / kappa_i)


def growth_prime(s, kappa_s, kappa_i):
    """Analytical derivative dg/ds."""
    den = kappa_s + s + s * s / kappa_i
    return (kappa_s - s * s / kappa_i) / (den * den)


def rhs(tau, y, p):
    """Two-dimensional nonautonomous bacterial model."""
    s, x = y
    delta = p["delta"]
    ks = p["kappa_s"]
    ki = p["kappa_i"]
    gamma = p["gamma"]
    A = p["A"]
    Omega = p["Omega"]

    g = growth(s, ks, ki)
    forcing = 1.0 + A * np.sin(Omega * tau)

    ds = delta * (1.0 - s) - g * x
    dx = (g - delta - gamma * forcing) * x
    return np.array([ds, dx])


def jacobian(tau, y, p):
    """Jacobian of the state equations with respect to [s, x]."""
    s, x = y
    delta = p["delta"]
    ks = p["kappa_s"]
    ki = p["kappa_i"]
    gamma = p["gamma"]
    A = p["A"]
    Omega = p["Omega"]

    g = growth(s, ks, ki)
    gp = growth_prime(s, ks, ki)
    forcing = 1.0 + A * np.sin(Omega * tau)

    return np.array(
        [
            [-delta - gp * x, -g],
            [gp * x, g - delta - gamma * forcing],
        ],
        dtype=float,
    )


def augmented_rhs(tau, z, p):
    """State equations plus one tangent vector for LLE calculation."""
    y = z[:2]
    v = z[2:]
    dy = rhs(tau, y, p)
    dv = jacobian(tau, y, p) @ v
    return np.concatenate([dy, dv])


def integrate_state(p):
    """Integrate through transient + analysis interval with dense sampling."""
    period = 2.0 * np.pi / p["Omega"]
    t_trans = N_TRANSIENT_PERIODS * period
    t_end = (N_TRANSIENT_PERIODS + N_ANALYSIS_PERIODS) * period

    # First remove the transient.
    sol_trans = solve_ivp(
        lambda t, y: rhs(t, y, p),
        (0.0, t_trans),
        Y0,
        method="DOP853",
        rtol=RTOL,
        atol=ATOL,
        max_step=period / 300.0,
    )
    y_trans = sol_trans.y[:, -1]

    # Analysis interval sampled uniformly for maxima/plots.
    n_samples = N_ANALYSIS_PERIODS * SAMPLES_PER_PERIOD + 1
    t_eval = np.linspace(t_trans, t_end, n_samples)
    sol = solve_ivp(
        lambda t, y: rhs(t, y, p),
        (t_trans, t_end),
        y_trans,
        method="DOP853",
        t_eval=t_eval,
        rtol=RTOL,
        atol=ATOL,
        max_step=period / 300.0,
        dense_output=True,
    )
    return period, t_trans, t_end, sol


def largest_lyapunov(p, y_start, t_start, n_periods=120):
    """
    Benettin-type LLE using the exact variational equations.
    The tangent vector is renormalized ten times per forcing period.
    """
    period = 2.0 * np.pi / p["Omega"]
    renorm_dt = period / 10.0
    n_steps = int(n_periods * period / renorm_dt)

    v = np.array([1.0, 1.0], dtype=float)
    v /= np.linalg.norm(v)
    y = y_start.copy()
    t0 = t_start
    log_sum = 0.0

    for _ in range(n_steps):
        z0 = np.concatenate([y, v])
        t1 = t0 + renorm_dt
        sol = solve_ivp(
            lambda t, z: augmented_rhs(t, z, p),
            (t0, t1),
            z0,
            method="DOP853",
            rtol=RTOL,
            atol=ATOL,
            max_step=renorm_dt / 20.0,
        )
        z1 = sol.y[:, -1]
        y = z1[:2]
        v = z1[2:]
        norm_v = np.linalg.norm(v)
        if not np.isfinite(norm_v) or norm_v <= 0.0:
            raise RuntimeError("Tangent-vector integration failed.")
        log_sum += np.log(norm_v)
        v /= norm_v
        t0 = t1

    total_time = n_steps * renorm_dt
    return log_sum / total_time


def poincare_points(sol, p, t_trans, n_periods=N_ANALYSIS_PERIODS):
    """Sample once per forcing period after the transient."""
    period = 2.0 * np.pi / p["Omega"]
    times = t_trans + np.arange(1, n_periods + 1) * period
    pts = sol.sol(times).T
    return times, pts


def main():
    period, t_trans, t_end, sol = integrate_state(PARAMS)
    p_times, p_pts = poincare_points(sol, PARAMS, t_trans)

    # LLE starts at the beginning of the analyzed post-transient trajectory.
    y_start = sol.y[:, 0]
    lle = largest_lyapunov(PARAMS, y_start, t_trans, n_periods=N_ANALYSIS_PERIODS)

    print("\nUV-C-forced bacterial model: single-run diagnostic")
    print("------------------------------------------------")
    print(f"Forcing period T = {period:.6f}")
    print(f"Largest Lyapunov exponent = {lle:.8f} (dimensionless time^-1)")
    if lle > 1e-4:
        print("Preliminary classification: positive-LLE candidate (chaotic).")
    elif lle < -1e-4:
        print("Preliminary classification: asymptotically stable periodic candidate.")
    else:
        print("Preliminary classification: near-zero LLE; inspect Poincare geometry.")
    print("This classification must be confirmed by longer-time convergence tests.\n")

    # Save raw analyzed trajectory and Poincare points.
    np.savetxt(
        OUTDIR / "trajectory.csv",
        np.column_stack([sol.t, sol.y[0], sol.y[1]]),
        delimiter=",",
        header="tau,s,x",
        comments="",
    )
    np.savetxt(
        OUTDIR / "poincare.csv",
        np.column_stack([p_times, p_pts]),
        delimiter=",",
        header="tau,s,x",
        comments="",
    )

    # Plot only the final 12 periods in the time-series panel for readability.
    mask = sol.t >= (t_end - 12.0 * period)
    tau_local = sol.t[mask] - sol.t[mask][0]
    s_local = sol.y[0, mask]
    x_local = sol.y[1, mask]
    forcing_local = 1.0 + PARAMS["A"] * np.sin(PARAMS["Omega"] * sol.t[mask])

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.3), constrained_layout=True)

    ax = axes[0, 0]
    scaled_forcing = forcing_local / np.max(forcing_local) * np.max(x_local)
    ax.plot(tau_local / period, x_local, lw=1.0, label=r"$x$")
    ax.plot(tau_local / period, scaled_forcing,
            lw=0.8, alpha=0.65, label=r"$m(\tau)$")
    ax.set_xlabel(r"$\tau/T_f$")
    ax.set_ylabel(r"$x$ (dimensionless)")
    ymax = max(np.max(x_local), np.max(scaled_forcing))
    ax.set_ylim(0.0, 1.18 * ymax)
    ax.legend(loc="upper left", frameon=False, fontsize=11)
    ax.text(-0.12, 1.03, "(a)", transform=ax.transAxes, fontweight="bold", va="bottom")

    ax = axes[0, 1]
    ax.plot(sol.y[0], sol.y[1], lw=0.9)
    ax.set_xlabel(r"$s$ (dimensionless)")
    ax.set_ylabel(r"$x$ (dimensionless)")
    ax.text(-0.12, 1.03, "(b)", transform=ax.transAxes, fontweight="bold", va="bottom")

    ax = axes[1, 0]
    ax.scatter(p_pts[:, 0], p_pts[:, 1], s=13)
    ax.set_xlabel(r"$s_n$ (dimensionless)")
    ax.set_ylabel(r"$x_n$ (dimensionless)")
    ax.text(-0.12, 1.03, "(c)", transform=ax.transAxes, fontweight="bold", va="bottom")

    ax = axes[1, 1]
    ax.plot(np.arange(1, len(p_pts) + 1), p_pts[:, 1], marker="o", ms=2.8, lw=0.6)
    ax.set_xlabel(r"stroboscopic index $n$")
    ax.set_ylabel(r"$x_n$ (dimensionless)")
    ax.text(0.03, 0.95, fr"$\lambda_{{\max}}={lle:.5f}$", transform=ax.transAxes,
            ha="left", va="top")
    ax.text(-0.12, 1.03, "(d)", transform=ax.transAxes, fontweight="bold", va="bottom")

    fig.savefig(OUTDIR / "fig01_single_run.png", dpi=300)
    fig.savefig(OUTDIR / "fig01_single_run.pdf")
    plt.close(fig)

    print(f"Saved outputs in: {OUTDIR.resolve()}")


if __name__ == "__main__":
    main()

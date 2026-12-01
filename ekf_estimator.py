"""
SnailBot EKF estimator, written to match the class EKF equations:

  (1) x̂_{k|k-1} = f_k( x̂_{k-1|k-1}, u_{k-1}, 0 )
  (2) P_{k|k-1} = A'_{k-1} P_{k-1|k-1} A'_{k-1}^T + E'_{k-1} Q_{k-1} E'_{k-1}^T
  (3) x̂_{k|k}   = x̂_{k|k-1} + L_k ( y_k - h_k( x̂_{k|k-1}, u_k, 0 ) )
  (4) L_k       = P_{k|k-1} C'_k^T ( C'_k P_{k|k-1} C'_k^T + F'_k R_k F'_k^T )^{-1}
  (5) P_{k|k}   = P_{k|k-1} - L_k C'_k P_{k|k-1}

with the Jacobians
  A' = ∂f/∂x,  E' = ∂f/∂w,  C' = ∂h/∂x,  F' = ∂h/∂v   (evaluated at w = 0, v = 0)

Data: tension-test spreadsheet, column 1 = time [min], column 2 = force [N],
      motor off (A) -> on (B) -> off (C).
Input u_k = motor on/off (1 in region B, 0 in region C).
Output y_k = measured adhesive force F_k (sensor offset removed).

Estimator 1 - motor on (region B): WAVE EKF
    x = [theta, w, c0, a1, b1, ..., a4, b4]
        theta = wave phase, w = corkscrew speed [rad/s], c0, a_j, b_j = force-wave shape
    f:  theta_k = theta_{k-1} + w_{k-1} dt + noise,  others = previous + noise
    h:  y = c0 + sum_j (a_j cos(j theta) + b_j sin(j theta)) + v
    -> N = 30 w / pi  [RPM]

Estimator 2 - motor off (region C): HOLDING-FORCE EKF
    x = [x1, x2, Finf, tau1, tau2]
    f:  x1_k = x1 - dt x1/tau1,  x2_k = x2 - dt x2/tau2,  others constant  (+ noise)
    h:  y = Finf - x1 - x2 + v
    -> sustained adhesion Finf [N], settling times tau1, tau2 [s]

Usage:  python ekf_estimator.py                 (uses the .xlsx file next to this script,
                                                 prints results and saves figures to ekf_plots/)
        python ekf_estimator.py data.xlsx       (a specific file)
        python ekf_estimator.py --no-plots      (results only)
"""

import sys
import numpy as np

try:                                   # Windows consoles: avoid crashes on special characters
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import openpyxl
from scipy.signal import find_peaks

FS = 200.0          # filter rate [Hz]
DT = 1 / FS


# ----------------------------------------------------------------- data
def load(path):
    ws = openpyxl.load_workbook(path, data_only=True, read_only=True).worksheets[0]
    d = np.array([r[:2] for r in ws.iter_rows(min_row=2, values_only=True)
                  if r[0] is not None and r[1] is not None], float)
    t_raw, F_raw = d[:, 0] * 60.0, d[:, 1]               # minutes -> seconds
    edges = np.arange(t_raw[0], t_raw[-1] + DT, DT)      # resample to 200 Hz
    idx = np.digitize(t_raw, edges) - 1
    cnt = np.bincount(idx, minlength=len(edges))
    keep = cnt > 0
    F = np.bincount(idx, F_raw, len(edges))[keep] / cnt[keep]
    return edges[keep] + DT / 2, F


def split_regions(t, F):
    """Motor-on = where the force wiggles far more than the resting noise."""
    w = int(0.4 * FS)
    pad = np.pad(F, (w // 2, w - w // 2 - 1), mode="edge")
    roll = np.array([pad[i:i + w].std() for i in range(len(F))])
    on = roll > max(20 * np.median(roll[: int(FS)]), 0.05)
    t_on = t[np.argmax(on)] + 0.2
    t_off = t[len(on) - np.argmax(on[::-1]) - 1] - 0.2
    return t_on, t_off


# ----------------------------------------------------------------- Jacobians
def jacobian(fun, z, eps=1e-6):
    """Numerical Jacobian of fun with respect to vector z."""
    z = np.asarray(z, float)
    f0 = np.atleast_1d(fun(z))
    J = np.zeros((len(f0), len(z)))
    for j in range(len(z)):
        dz = np.zeros(len(z)); dz[j] = eps * max(1.0, abs(z[j]))
        J[:, j] = (np.atleast_1d(fun(z + dz)) - f0) / dz[j]
    return J


# ----------------------------------------------------------------- EKF (eqs 1-5)
def ekf(f, h, x0, P0, Q, R, y, u):
    """
    f(x, u, w) -> next state     (w = process noise, same size as x)
    h(x, u, v) -> measurement    (v = measurement noise, scalar)
    Returns estimates x̂_{k|k}, their 1-sigma, normalized innovations, and the
    predicted measurement h(x̂_{k|k-1}).
    """
    n = len(x0)
    x = np.asarray(x0, float).copy()           # x̂_{0|0}
    P = np.asarray(P0, float).copy()           # P_{0|0}
    w0, v0 = np.zeros(n), np.zeros(1)
    Rm = np.atleast_2d(R)
    est, sig, nu = np.zeros((len(y), n)), np.zeros((len(y), n)), np.zeros(len(y))
    yhat = np.zeros(len(y))

    for k in range(len(y)):
        if k:
            # Jacobians at the previous estimate
            A = jacobian(lambda z: f(z, u[k - 1], w0), x)              # A'_{k-1}
            E = jacobian(lambda w: f(x, u[k - 1], w), w0)              # E'_{k-1}
            # (1) predict state
            x = f(x, u[k - 1], w0)                                     # x̂_{k|k-1}
            # (2) predict covariance
            P = A @ P @ A.T + E @ Q @ E.T                              # P_{k|k-1}

        # Jacobians at the predicted state
        C = jacobian(lambda z: h(z, u[k], v0), x)                      # C'_k  (1 x n)
        Fv = jacobian(lambda v: h(x, u[k], v), v0)                     # F'_k  (1 x 1)

        S = C @ P @ C.T + Fv @ Rm @ Fv.T                               # innovation covariance
        L = P @ C.T @ np.linalg.inv(S)                                 # (4) gain L_k
        yhat[k] = np.atleast_1d(h(x, u[k], v0))[0]                     # predicted force
        e = y[k] - yhat[k]                                             # innovation (error)
        e = np.atleast_1d(e)
        x = x + (L @ e)                                                # (3) x̂_{k|k}
        P = P - L @ C @ P                                              # (5) P_{k|k}

        est[k], sig[k] = x, np.sqrt(np.diag(P))
        nu[k] = e[0] / np.sqrt(S[0, 0])
    return est, sig, nu, yhat


# ----------------------------------------------------------------- model 1: wave
def make_wave_model(K):
    def f(x, u, w):
        xn = x + w                                   # all states: previous + noise
        xn[0] = x[0] + u * x[1] * DT + w[0]          # phase advances at speed w (motor on)
        return xn

    def h(x, u, v):
        th, out = x[0], x[2]
        for j in range(1, K + 1):
            out += x[1 + 2 * j] * np.cos(j * th) + x[2 + 2 * j] * np.sin(j * th)
        return np.array([out + v[0]])
    return f, h


def wave_ekf(t, F, R, K=4):
    # starting guess for speed: spacing of the big force troughs
    pk, _ = find_peaks(-F, distance=int(0.3 * FS), prominence=0.5 * np.ptp(F))
    w0 = 2 * np.pi / np.median(np.diff(t[pk]))
    # starting guess for the wave shape: least-squares fit at that speed
    cols = [np.ones_like(t)]
    for j in range(1, K + 1):
        cols += [np.cos(j * w0 * t), np.sin(j * w0 * t)]
    coef = np.linalg.lstsq(np.column_stack(cols), F, rcond=None)[0]

    n = 3 + 2 * K
    x0 = np.concatenate([[w0 * t[0], w0], coef])
    P0 = np.diag([0.3 ** 2, (0.05 * w0) ** 2] + [0.05 ** 2] * (n - 2))
    Q = np.diag([1e-6, 1e-5] + [1e-6] * (n - 2)) * DT
    f, h = make_wave_model(K)
    u = np.ones(len(F))                              # motor on
    return ekf(f, h, x0, P0, Q, R, F, u)


# ----------------------------------------------------------------- model 2: holding force
def holding_f(x, u, w):
    x1, x2, Finf, tau1, tau2 = x
    return np.array([x1 - DT * x1 / tau1,
                     x2 - DT * x2 / tau2,
                     Finf, tau1, tau2]) + w


def holding_h(x, u, v):
    return np.array([x[2] - x[0] - x[1] + v[0]])     # F = Finf - x1 - x2


def holding_ekf(F, R):
    x0 = np.array([0.1, 0.1, F[0] + 0.2, 0.5, 5.0])
    P0 = np.diag([0.1 ** 2, 0.1 ** 2, 0.2 ** 2, 0.5 ** 2, 5.0 ** 2])
    Q = np.diag([1e-7, 1e-7, 1e-8, 1e-6, 1e-4]) * DT
    u = np.zeros(len(F))                             # motor off
    return ekf(holding_f, holding_h, x0, P0, Q, R, F, u)



# ----------------------------------------------------------------- figures
def make_figures(outdir, t, F, A, B, C, t_on, t_off, rB, rC):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    estB, sigB, nuB, yhB = rB
    estC, sigC, nuC, yhC = rC
    tB, tC = t[B], t[C]
    saved = []

    def save(fig, name):
        fig.tight_layout()
        path = os.path.join(outdir, name + ".png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        saved.append(path)

    def shade(ax):
        for a, b, c, lab in ((t[0], t_on, "plum", "A: off"), (t_on, t_off, "lightsalmon", "B: motor on"),
                             (t_off, t[-1], "lightblue", "C: off")):
            ax.axvspan(a, b, color=c, alpha=0.3, lw=0)
            ax.text((a + b) / 2, 0.95, lab, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=9)

    # 1. measured vs EKF-predicted force, whole test
    fig, ax = plt.subplots(figsize=(10, 4.5))
    shade(ax)
    ax.plot(t, F, color="0.55", lw=0.6, label="measured force")
    ax.plot(tB, yhB, color="darkorange", lw=1.0, label="wave EKF prediction")
    ax.plot(tC, yhC, color="purple", lw=1.4, label="holding-force EKF prediction")
    ax.set_xlabel("time [s]"); ax.set_ylabel("adhesive force [N]")
    ax.set_title("Measured force and EKF prediction")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "ekf_01_force_measured_vs_predicted")

    # 2. zoom: 3 cycles in region B
    w = estB[-1, 1]
    m = (tB > tB[0] + 3) & (tB < tB[0] + 3 + 3 * 2 * np.pi / w)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(tB[m], F[B][m], color="0.4", lw=1, label="measured")
    ax.plot(tB[m], yhB[m], color="darkorange", lw=1.5, label="wave EKF prediction")
    ax.set_xlabel("time [s]"); ax.set_ylabel("force [N]")
    ax.set_title("Motor on: wave EKF tracking the force (3 cycles)")
    ax.legend(fontsize=8)
    save(fig, "ekf_02_wave_tracking_zoom")

    # 3. corkscrew speed estimate
    N, sN = estB[:, 1] * 30 / np.pi, sigB[:, 1] * 30 / np.pi
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(tB, N, color="darkorange", label="EKF estimate")
    ax.fill_between(tB, N - 2 * sN, N + 2 * sN, color="darkorange", alpha=0.25, label="±2σ")
    ax.set_ylim(N[-1] * 0.85, N[-1] * 1.15)
    ax.set_xlabel("time [s]"); ax.set_ylabel("N [RPM]")
    ax.set_title(f"Estimated corkscrew speed: {N[-1]:.2f} ± {sN[-1]:.2f} RPM")
    ax.legend(fontsize=8)
    save(fig, "ekf_03_motor_speed")

    # 4. sustained adhesion
    tc = tC - tC[0]
    Fi, sF = estC[:, 2], sigC[:, 2]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(tc, F[C], color="0.6", lw=0.6, label="measured force")
    ax.plot(tc, Fi, color="purple", lw=1.5, label="F∞ estimate")
    ax.fill_between(tc, Fi - 2 * sF, Fi + 2 * sF, color="purple", alpha=0.2, label="±2σ")
    ax.set_ylim(0, max(0.5, 1.5 * Fi[-1]))
    ax.set_xlabel("time since motor off [s]"); ax.set_ylabel("force [N]")
    ax.set_title(f"Estimated sustained adhesion: F∞ = {Fi[-1]:.3f} N")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "ekf_04_sustained_adhesion")

    # 5. settling time constants
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for j, col, lab in ((3, "darkorange", "fast τ1"), (4, "teal", "slow τ2")):
        ax.plot(tc, estC[:, j], color=col, label=f"{lab} = {estC[-1, j]:.2f} ± {sigC[-1, j]:.2f} s")
        ax.fill_between(tc, estC[:, j] - 2 * sigC[:, j], estC[:, j] + 2 * sigC[:, j], color=col, alpha=0.2)
    ax.set_ylim(0, 8)
    ax.set_xlabel("time since motor off [s]"); ax.set_ylabel("τ [s]")
    ax.set_title("Estimated settling time constants (±2σ)")
    ax.legend(fontsize=8)
    save(fig, "ekf_05_time_constants")

    # 6-7. innovations (error check)
    for name, tt, nu, title, xl in (("ekf_06_innovations_motor_on", tB, nuB, "Motor on: wave EKF errors", "time [s]"),
                                    ("ekf_07_innovations_motor_off", tc, nuC, "Motor off: holding-force EKF errors",
                                     "time since motor off [s]")):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(tt, nu, ".", ms=1.5, color="0.35")
        ax.axhline(2, color="r", ls=":"); ax.axhline(-2, color="r", ls=":")
        ax.axhline(0, color="k", lw=0.6)
        q = nu[int(0.5 * FS):]
        ax.set_title(f"{title} (normalized innovation)\nmean {q.mean():+.2f}, spread {q.std():.2f}, "
                     f"{100*np.mean(np.abs(q) > 2):.1f}% outside ±2", fontsize=10)
        ax.set_xlabel(xl)
        ax.set_ylabel("error / expected error")
        ax.set_ylim(-6, 6)
        save(fig, name)
    return saved

# ----------------------------------------------------------------- run
def check(nu):
    nu = nu[int(0.5 * FS):]
    return (f"error check: mean {nu.mean():+.2f} (want 0), spread {nu.std():.2f} (want 1), "
            f"{100*np.mean(np.abs(nu) > 2):.1f}% outside +/-2 (want ~5%)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", nargs="?", default=None,
                    help="tension-test spreadsheet (default: the .xlsx file next to this script)")
    ap.add_argument("--no-plots", action="store_true", help="only print results, no figures")
    ap.add_argument("--outdir", default="ekf_plots", help="folder for the figures")
    args = ap.parse_args()

    # ---- find the spreadsheet --------------------------------------------
    # Set DATA_FILE to a file name to always use that file, e.g.
    # DATA_FILE = "analysis_used_samples - Copy.xlsx"
    DATA_FILE = None
    import os, glob
    here = os.path.dirname(os.path.abspath(__file__))
    path = args.xlsx or DATA_FILE
    if path is None:
        found = sorted(f for f in glob.glob(os.path.join(here, "*.xlsx"))
                       if not os.path.basename(f).startswith("~$"))   # skip Excel lock files
        if not found:
            sys.exit(f"No .xlsx file found in {here}. Put the spreadsheet there or pass its path.")
        if len(found) > 1:
            print("Several spreadsheets found, using the first one:")
            for f in found:
                print("   ", os.path.basename(f))
        path = found[0]
    elif not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(here, path)          # look next to the script too
    print(f"reading {path}\n")
    if not os.path.isabs(args.outdir):
        args.outdir = os.path.join(here, args.outdir)   # save figures next to the script

    t, F = load(path)
    t_on, t_off = split_regions(t, F)
    A, B, C = t < t_on - 0.1, (t > t_on + 1.0) & (t < t_off - 0.1), t > t_off + 0.3
    F = F - F[A].mean()                              # remove sensor offset
    R_A = F[A].var()                                 # sensor noise at rest

    print(f"regions: A 0-{t_on:.2f} s, B {t_on:.2f}-{t_off:.2f} s, C {t_off:.2f}-{t[-1]:.2f} s")
    print(f"sensor noise (region A): sigma = {np.sqrt(R_A):.4f} N\n")

    # region B: noise is bigger with the motor running (vibration)
    rB = wave_ekf(t[B], F[B], R=0.066 ** 2)
    est, sig, nu, _ = rB
    w, sw = est[-1, 1], sig[-1, 1]
    print("ESTIMATOR 1 - motor on (wave EKF, 4 harmonics)")
    print(f"  corkscrew speed  N = {w*30/np.pi:.2f} +/- {sw*30/np.pi:.2f} RPM   (w = {w:.3f} rad/s)")
    print(f"  mean force while running c0 = {est[-1, 2]:+.3f} N")
    print("  " + check(nu) + "\n")

    rC = holding_ekf(F[C], R=max(R_A, 0.0037 ** 2 / 12))
    est, sig, nu, _ = rC
    print("ESTIMATOR 2 - motor off (holding-force EKF)")
    print(f"  sustained adhesion F_inf = {est[-1, 2]:.3f} +/- {sig[-1, 2]:.3f} N")
    print(f"  fast settling tau1 = {est[-1, 3]:.2f} +/- {sig[-1, 3]:.2f} s")
    print(f"  slow settling tau2 = {est[-1, 4]:.2f} +/- {sig[-1, 4]:.2f} s")
    print("  " + check(nu))

    if not args.no_plots:
        print()
        for path in make_figures(args.outdir, t, F, A, B, C, t_on, t_off, rB, rC):
            print(f"saved {path}")
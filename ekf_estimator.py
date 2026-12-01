"""
Data: tension-test spreadsheet, column 1 = time [min], column 2 = force [N],
      motor off (A) -> on (B) -> off (C).
Input u_k = motor on/off (1 in region B, 0 in region C).
Output y_k = measured adhesive force F_k (sensor offset removed).

Estimator 1 - motor on (region B): WAVE EKF
    x = [theta, c0, a1, b1, ..., a4, b4]
        theta = wave phase, c0, a_j, b_j = force-wave shape
    f:  theta_k = theta_{k-1} + u w dt + noise,  others = previous + noise
        w = N pi / 30 is a known constant (N_MOTOR = 39.1 RPM), not estimated
    h:  y = c0 + sum_j (a_j cos(j theta) + b_j sin(j theta)) + v

Estimator 2 - motor off (region C): HOLDING-FORCE EKF
    x = [x1, x2, Finf, tau1, tau2]
    f:  x1_k = x1 - dt x1/tau1,  x2_k = x2 - dt x2/tau2,  others constant  (+ noise)
    h:  y = Finf - x1 - x2 + v
    -> sustained adhesion Finf [N], settling times tau1, tau2 [s]

Estimator 3 - motor on and off: PRESSURE MODEL EKF (physical model from the proposal)
    x = [P, V],  P' = -(P/V)V' + (P_amb - P)/tau,  V' = (W A q N pi/30)[sin(a/q - phi) - sin(b/q - phi)]
    y = A_f (P_amb - P).  Set the robot geometry in GEOM below.

"""

import sys
import numpy as np

try:                                   # Windows consoles: avoid crashes on special characters
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import openpyxl

FS = 200.0          # filter rate [Hz]
DT = 1 / FS

# Corkscrew speed: known constant (matches the 39.1 RPM seen in the data)
N_MOTOR = 39.1                        # [RPM]
W_MOTOR = N_MOTOR * np.pi / 30         # w = N pi / 30  [rad/s]

# ----------------------------------------------------------------- SnailBot geometry
# Used only by estimator 3 (pressure model). Replace with the measured robot values.
GEOM = dict(
    W=0.035,                  # foot width [m]
    A=0.0015,                 # wave amplitude [m]
    q=0.015 / (2 * np.pi),    # helix pitch / 2 pi [m]
    L=0.060,                  # wavy foot length [m]
    L_s=0.004,                # skirt chamber length [m]
    d_s=0.001,                # skirt depth [m]
    tau=20.0,                 # leak time constant [s] (fixed parameter in x = [P, V])
    P_amb=101325.0,           # ambient pressure [Pa]
)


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
        xn[0] = x[0] + u * W_MOTOR * DT + w[0]       # phase advances at the known motor speed
        return xn

    def h(x, u, v):
        th, out = x[0], x[1]                         # x[1] = c0
        for j in range(1, K + 1):
            out += x[2 * j] * np.cos(j * th) + x[2 * j + 1] * np.sin(j * th)
        return np.array([out + v[0]])
    return f, h


def wave_ekf(t, F, R, K=4):
    w0 = W_MOTOR                                     # known motor speed
    # starting guess for the wave shape and phase: least-squares fit at that speed
    cols = [np.ones_like(t)]
    for j in range(1, K + 1):
        cols += [np.cos(j * w0 * t), np.sin(j * w0 * t)]
    coef = np.linalg.lstsq(np.column_stack(cols), F, rcond=None)[0]

    n = 2 + 2 * K
    x0 = np.concatenate([[w0 * t[0]], coef])
    P0 = np.diag([0.3 ** 2] + [0.05 ** 2] * (n - 1))
    Q = np.diag([1e-4] + [1e-6] * (n - 1)) * DT     # phase noise absorbs small speed error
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




# ----------------------------------------------------------------- estimator 3: pressure model
def pressure_ekf(t, F, u, w_motor, R, g=GEOM, q_p=20.0 ** 2, q_V=1e-14):
    """
    Physical model, x = [P, V]  (P = pressure in the sealed back pocket, V = its volume):

        P' = -(P/V) V' + (P_amb - P)/tau
        V' = (W A q w) [ sin(a/q - phi) - sin(b/q - phi) ],   w = N pi / 30
        y  = A_f (P_amb - P)                                   (measured suction force)

    a = 0 (back skirt), b = first trough. When a new trough enters at the back, the
    pocket is split off and V is reset to the new (small) pocket volume.

    EKF written out with the closed-form 2x2 terms:
        A' = [[a_, b_], [0, 1]],  a_ = 1 + dt(-V'/V - 1/tau),  b_ = dt P V'/V^2
        M  = A' P A'^T + Q               (eq 2, full matrix incl. off-diagonal P12)
        C' = [c, 0],  c = -A_f
        L  = c / (c^2 M11 + R) [M11, M21]^T          (eq 4)
        x  = x^- + L (y - y_hat)                     (eq 3)
        P  = M - L C' M                              (eq 5)
    Returns the EKF result and an open-loop run (model with no measurement updates).
    """
    W, A, q, Lf, Ls, ds, tau, Pa = (g[k] for k in ("W", "A", "q", "L", "L_s", "d_s", "tau", "P_amb"))
    A_f = W * (Lf + 2 * Ls)
    c = -A_f
    Vch = W * ds * Ls

    def first_trough(phi):
        m = np.floor((np.pi / 2 - phi) / (2 * np.pi)) + 1          # smallest m with x_m > 0
        return m, q * (phi - np.pi / 2 + 2 * np.pi * m)

    def V_geom(phi):
        _, b = first_trough(phi)
        return W * A * (b - q * (np.cos(b / q - phi) - np.cos(-phi))) + Vch

    def V_dot(phi, w):
        _, b = first_trough(phi)
        return W * A * q * w * (np.sin(-phi) - np.sin(b / q - phi))

    n = len(F)
    Rk = np.broadcast_to(np.asarray(R, float), (n,))
    phi = 0.0
    m_prev, _ = first_trough(phi)
    x = np.array([Pa, V_geom(phi)])                                # [P, V]
    Pc = np.diag([50.0 ** 2, (1e-3 * x[1]) ** 2])                 # covariance
    x_ol = x.copy()                                                # open-loop model
    est, sig, nu, yhat = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n), np.zeros(n)
    y_ol = np.zeros(n)

    for k in range(n):
        if k:
            w = u[k - 1] * w_motor
            Vd = V_dot(phi, w)
            P_, V_ = x
            # (1) predict state
            x = np.array([P_ + DT * (-P_ / V_ * Vd + (Pa - P_) / tau), V_ + DT * Vd])
            x_ol = np.array([x_ol[0] + DT * (-x_ol[0] / x_ol[1] * Vd + (Pa - x_ol[0]) / tau),
                             x_ol[1] + DT * Vd])
            # (2) predict covariance, closed form
            a_ = 1 + DT * (-Vd / V_ - 1 / tau)
            b_ = DT * P_ * Vd / V_ ** 2
            P11, P12, P22 = Pc[0, 0], Pc[0, 1], Pc[1, 1]
            M11 = a_ ** 2 * P11 + 2 * a_ * b_ * P12 + b_ ** 2 * P22 + q_p
            M21 = a_ * P12 + b_ * P22
            M22 = P22 + q_V
            Pc = np.array([[M11, M21], [M21, M22]])
            # advance the wave; reset V when a new trough enters at the back skirt
            phi += w * DT
            m_now, _ = first_trough(phi)
            if m_now != m_prev:
                x[1] = x_ol[1] = V_geom(phi)
                m_prev = m_now
        # (4) gain
        M11, M21 = Pc[0, 0], Pc[1, 0]
        S = c ** 2 * M11 + Rk[k]
        L = (c / S) * np.array([M11, M21])
        # (3) update with the measured force
        yhat[k] = A_f * (Pa - x[0])
        e = F[k] - yhat[k]
        x = x + L * e
        # (5) covariance update  P = M - L C' M
        Pc = Pc - np.outer(L, c * Pc[0, :])
        est[k], sig[k], nu[k] = x, np.sqrt(np.diag(Pc)), e / np.sqrt(S)
        y_ol[k] = A_f * (Pa - x_ol[0])
    return est, sig, nu, yhat, y_ol, A_f


def pressure_figures(outdir, t, F, t_on, t_off, rP):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    est, sig, nu, yhat, y_ol, A_f = rP
    saved = []

    def save(fig, name):
        fig.tight_layout()
        path = os.path.join(outdir, name + ".png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        saved.append(path)

    def shade(ax):
        for a, b, col, lab in ((t[0], t_off, "lightsalmon", "B: motor on"), (t_off, t[-1], "lightblue", "C: off")):
            ax.axvspan(a, b, color=col, alpha=0.3, lw=0)
            ax.text((a + b) / 2, 0.95, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9)

    # 8. output: measured vs EKF prediction (pressure model)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    shade(ax)
    ax.plot(t, F, color="0.45", lw=0.6, label="measured output  y = F")
    ax.plot(t, yhat, color="tab:red", lw=0.8, label="predicted output  ŷ = A_f (P_amb − P̂⁻)")
    ax.set_xlabel("time [s]"); ax.set_ylabel("output y: force [N]")
    ax.set_title("Pressure model x = [P, V]: measured vs predicted output (with EKF corrections)")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "ekf_08_pressure_model_output")

    # 9. model alone (no corrections) vs measured
    fig, ax = plt.subplots(figsize=(10, 4.5))
    shade(ax)
    ax.plot(t, y_ol, color="tab:red", lw=1.2, label="pressure model alone (no EKF corrections)")
    ax.plot(t, F, color="0.3", lw=0.8, label="measured output  y = F")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlabel("time [s]"); ax.set_ylabel("force [N] (symmetric log scale)")
    ax.set_title(f"Pressure model alone predicts up to {y_ol.max():.0f} N; measured max {F.max():.2f} N")
    ax.legend(fontsize=8, loc="center right")
    save(fig, "ekf_09_pressure_model_alone_vs_measured")

    # 10. estimated state: gauge suction P_amb - P
    s_hat = GEOM["P_amb"] - est[:, 0]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    shade(ax)
    ax.plot(t, s_hat, color="tab:green", lw=0.8, label="estimated state  P_amb − P̂")
    ax.fill_between(t, s_hat - 2 * sig[:, 0], s_hat + 2 * sig[:, 0], color="tab:green", alpha=0.2, label="±2σ")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("time [s]"); ax.set_ylabel("gauge suction [Pa]")
    ax.set_title(f"Estimated pocket suction (foot area A_f = {A_f*1e6:.0f} mm²)")
    ax.legend(fontsize=8)
    save(fig, "ekf_10_pressure_model_estimated_suction")

    # 11. output error
    fig, ax = plt.subplots(figsize=(10, 4.5))
    shade(ax)
    ax.plot(t, nu, ".", ms=1.2, color="0.35")
    ax.axhline(2, color="r", ls=":"); ax.axhline(-2, color="r", ls=":"); ax.axhline(0, color="k", lw=0.6)
    q_ = nu[int(0.5 * FS):]
    ax.set_title(f"Pressure model: output error (y − ŷ) / expected size\n"
                 f"mean {q_.mean():+.2f}, spread {q_.std():.2f}, {100*np.mean(np.abs(q_) > 2):.1f}% outside ±2",
                 fontsize=10)
    ax.set_xlabel("time [s]"); ax.set_ylabel("normalized output error")
    ax.set_ylim(-20, 20)
    save(fig, "ekf_11_pressure_model_output_error")
    return saved

# ----------------------------------------------------------------- figures
def make_figures(outdir, t, F, A, B, C, t_on, t_off, rB, rC):
    """Figures labelled by role:
         input  u  = motor on/off
         output y  = measured adhesive force F  (and the EKF's predicted output y_hat)
         estimated = states and parameters (x1, x2, F_inf, tau1, tau2)"""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    estB, sigB, nuB, yhB = rB
    estC, sigC, nuC, yhC = rC
    tB, tC = t[B], t[C]
    tc = tC - tC[0]
    u = ((t >= t_on) & (t <= t_off)).astype(float)
    saved = []
    C_Y, C_YH1, C_YH2, C_EST = "0.45", "darkorange", "purple", "tab:green"

    def save(fig, name):
        fig.tight_layout()
        path = os.path.join(outdir, name + ".png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        saved.append(path)

    def shade(ax, labels=True):
        for a, b, c, lab in ((t[0], t_on, "plum", "A: off"), (t_on, t_off, "lightsalmon", "B: motor on"),
                             (t_off, t[-1], "lightblue", "C: off")):
            ax.axvspan(a, b, color=c, alpha=0.3, lw=0)
            if labels:
                ax.text((a + b) / 2, 0.95, lab, transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=9)

    # 1. input u and output y (measured vs predicted)
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 3]})
    shade(ax0, labels=False)
    ax0.step(t, u, where="post", color="k")
    ax0.set_ylim(-0.2, 1.3); ax0.set_yticks([0, 1]); ax0.set_yticklabels(["off", "on"])
    ax0.set_ylabel("input u\n(motor)")
    ax0.set_title("EKF input and output")
    shade(ax1)
    ax1.plot(t, F, color=C_Y, lw=0.6, label="measured output  y = F")
    ax1.plot(tB, yhB, color=C_YH1, lw=1.0, label="predicted output  ŷ  (wave EKF)")
    ax1.plot(tC, yhC, color=C_YH2, lw=1.4, label="predicted output  ŷ  (holding-force EKF)")
    ax1.set_xlabel("time [s]"); ax1.set_ylabel("output y: adhesive force [N]")
    ax1.legend(loc="lower right", fontsize=8)
    save(fig, "ekf_01_input_and_output")

    # 2. zoom: output, measured vs predicted, motor on
    w = W_MOTOR
    m = (tB > tB[0] + 3) & (tB < tB[0] + 3 + 3 * 2 * np.pi / w)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(tB[m], F[B][m], color=C_Y, lw=1, label="measured output  y")
    ax.plot(tB[m], yhB[m], color=C_YH1, lw=1.5, label="predicted output  ŷ = h(x̂)")
    ax.set_xlabel("time [s]"); ax.set_ylabel("output y: force [N]")
    ax.set_title("Motor on: measured vs predicted output (3 cycles)")
    ax.legend(fontsize=8)
    save(fig, "ekf_02_output_tracking_motor_on")

    # 3. estimated hidden states x1, x2 (motor off)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for j, col, lab in ((0, "tab:red", "x₁ (fast part)"), (1, "tab:blue", "x₂ (slow part)")):
        ax.plot(tc, estC[:, j], color=col, label=f"estimated state  {lab}")
        ax.fill_between(tc, estC[:, j] - 2 * sigC[:, j], estC[:, j] + 2 * sigC[:, j], color=col, alpha=0.2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(-0.05, 0.25)
    ax.set_xlabel("time since motor off [s]"); ax.set_ylabel("force [N]")
    ax.set_title("Estimated hidden states (±2σ): the parts still settling, y = F∞ − x₁ − x₂")
    ax.legend(fontsize=8)
    save(fig, "ekf_03_estimated_hidden_states")

    # 4. measured output vs estimated parameter F_inf
    Fi, sF = estC[:, 2], sigC[:, 2]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(tc, F[C], color=C_Y, lw=0.6, label="measured output  y = F")
    ax.plot(tc, Fi, color=C_EST, lw=1.5, label="estimated parameter  F∞ (settled level)")
    ax.fill_between(tc, Fi - 2 * sF, Fi + 2 * sF, color=C_EST, alpha=0.2, label="±2σ")
    ax.set_ylim(0, max(0.5, 1.5 * Fi[-1]))
    ax.set_xlabel("time since motor off [s]"); ax.set_ylabel("force [N]")
    ax.set_title(f"Motor off: measured output and estimated settled level F∞ = {Fi[-1]:.3f} N")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "ekf_04_output_and_estimated_Finf")

    # 5. estimated parameters: settling time constants
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for j, col, lab in ((3, "tab:red", "τ₁ (fast)"), (4, "tab:blue", "τ₂ (slow)")):
        ax.plot(tc, estC[:, j], color=col,
                label=f"estimated parameter  {lab} = {estC[-1, j]:.2f} ± {sigC[-1, j]:.2f} s")
        ax.fill_between(tc, estC[:, j] - 2 * sigC[:, j], estC[:, j] + 2 * sigC[:, j], color=col, alpha=0.2)
    ax.set_ylim(0, 8)
    ax.set_xlabel("time since motor off [s]"); ax.set_ylabel("τ [s]")
    ax.set_title("Estimated parameters: settling time constants (±2σ)")
    ax.legend(fontsize=8)
    save(fig, "ekf_05_estimated_time_constants")

    # 6-7. output error (innovation)
    for name, tt, nu, title, xl in (
            ("ekf_06_output_error_motor_on", tB, nuB, "Motor on: output error (wave EKF)", "time [s]"),
            ("ekf_07_output_error_motor_off", tc, nuC, "Motor off: output error (holding-force EKF)",
             "time since motor off [s]")):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(tt, nu, ".", ms=1.5, color="0.35")
        ax.axhline(2, color="r", ls=":"); ax.axhline(-2, color="r", ls=":")
        ax.axhline(0, color="k", lw=0.6)
        q = nu[int(0.5 * FS):]
        ax.set_title(f"{title}: (y − ŷ) / expected size\nmean {q.mean():+.2f}, spread {q.std():.2f}, "
                     f"{100*np.mean(np.abs(q) > 2):.1f}% outside ±2", fontsize=10)
        ax.set_xlabel(xl)
        ax.set_ylabel("normalized output error")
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
    print("ESTIMATOR 1 - motor on (wave EKF, 4 harmonics)")
    print(f"  motor speed (known constant) N = {N_MOTOR} RPM")
    print(f"  mean force while running c0 = {est[-1, 1]:+.3f} N")
    print("  " + check(nu) + "\n")

    rC = holding_ekf(F[C], R=max(R_A, 0.0037 ** 2 / 12))
    est, sig, nu, _ = rC
    print("ESTIMATOR 2 - motor off (holding-force EKF)")
    print(f"  settled level F_inf (parameter) = {est[-1, 2]:.3f} +/- {sig[-1, 2]:.3f} N")
    print(f"  fast settling tau1 = {est[-1, 3]:.2f} +/- {sig[-1, 3]:.2f} s")
    print(f"  slow settling tau2 = {est[-1, 4]:.2f} +/- {sig[-1, 4]:.2f} s")
    print("  " + check(nu))

    # estimator 3: physical pressure model, from motor-on through the end
    w_motor = W_MOTOR                                # known motor speed [rad/s]
    P_ = t >= t_on
    uP = (t[P_] <= t_off).astype(float)
    RP = np.where(uP > 0, 0.066 ** 2, max(R_A, 0.0037 ** 2 / 12))
    rP = pressure_ekf(t[P_], F[P_], uP, w_motor, RP)
    estP, sigP, nuP, yhP, yolP, A_f = rP
    q_ = nuP[int(0.5 * FS):]
    print("\nESTIMATOR 3 - pressure model x = [P, V] (physical model, placeholder geometry)")
    print(f"  foot area A_f = {A_f*1e6:.0f} mm^2, leak tau = {GEOM['tau']:.0f} s (fixed)")
    print(f"  model alone predicts max force {yolP.max():.1f} N vs measured max {F[P_].max():.2f} N")
    print(f"  model alone at end {yolP[-1]:.2f} N vs measured at end {F[P_][-50:].mean():.3f} N")
    print(f"  estimated suction at end P_amb - P = {GEOM['P_amb'] - estP[-1, 0]:.0f} +/- {sigP[-1, 0]:.0f} Pa")
    for lab, msk in (("motor on ", uP[int(0.5 * FS):] > 0), ("motor off", uP[int(0.5 * FS):] == 0)):
        z = q_[msk]
        print(f"  error check {lab}: mean {z.mean():+.2f}, spread {z.std():.2f}, "
              f"{100*np.mean(np.abs(z) > 2):.1f}% outside +/-2, "
              f"lag-1 corr {np.corrcoef(z[:-1], z[1:])[0, 1]:+.2f} (want ~0: no pattern)")
    print("  note: the EKF matches y only by correcting the model every step (large q_p);")
    print("        the model alone is the honest test of the physics.")

    if not args.no_plots:
        print()
        for path in make_figures(args.outdir, t, F, A, B, C, t_on, t_off, rB, rC):
            print(f"saved {path}")
        for path in pressure_figures(args.outdir, t[P_], F[P_], t_on, t_off, rP):
            print(f"saved {path}")
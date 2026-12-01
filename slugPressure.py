"""
SnailBot pressure / adhesion model  (separate graph)

Uses the formulas from the MAE 278 proposal "Adhesive Parameter Estimation on
Gastropod Locomotion":

    foot shape          z(x,t)   = A sin( x/q - w t )         (2*pi*q = helix pitch)
    motor speed         w        = N * pi / 30                (N in RPM)
    mass-point velocity v_x(x,t) = -(1/q) A h w cos( x/q - w t )   (h = foot thickness)
    state dynamics      z''      = -w^2 z

Geometry (proposal Fig. 2): the substrate sits at z = -A, so every trough of
the wave touches it. Gap under the foot:  g(x,t) = A + z(x,t) = A (1 + sin(...)).
The skirt (depth d_s) closes off both ends.

Pressure mechanism (proposal p.2): the wave carries sealed pockets of trapped
fluid from back to front. At the FRONT, the skirt acts as a one-way valve: a
pocket that is squeezed above ambient pushes fluid out past the skirt, which
reseals behind it. At the BACK the skirt is sealed, so a newly forming pocket
gets nothing from outside. Repeating this leaves the pockets below ambient
pressure -> adhesive (suction) force.

Model of each pocket (region between two troughs, or trough and skirt):
  * trapped gas, isothermal:  p * V = const   (Boyle's law) while sealed
  * front pocket: if p > p_amb, fluid vents out until p = p_amb (one-way)
  * every pocket touches the side skirts, which leak slowly:
        d(pV)/dt = (p_amb V - pV) / TAU_LEAK
  * pressure cannot drop below the vapour pressure of water (cavitation)
  * adhesive force = sum over pockets of (p_amb - p) * pocket footprint area

Motor schedule follows the tension-test in Fig. 3: off -> on -> off.

Run:  python pressure_graph.py           -> live window
      python pressure_graph.py --save    -> pressure_graph.gif
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib import cm, colors

# ---------------- parameters (replace with measured SnailBot values) ----------------
L = 0.060            # length of the wavy foot section [m]
PITCH = 0.015        # helix pitch 2*pi*q [m]
q = PITCH / (2 * np.pi)
A = 0.0015           # wave amplitude [m]
h = 0.005            # foot thickness [m] (only used for v_x)
W = 0.035            # foot width [m]
D_S = 0.001          # skirt depth d_s [m] -> height of the end chambers
L_S = 0.004          # length of each end chamber inside the skirt [m]

N_ON = 60.0          # motor speed when on [RPM]
T_ON, T_OFF, T_END = 1.0, 7.0, 12.0   # motor off -> on at T_ON -> off at T_OFF

P_AMB = 101325.0     # ambient pressure [Pa]
P_VAP = 2340.0       # water vapour pressure at 20 C [Pa] (floor)
TAU_LEAK = 20.0      # skirt leak time constant [s]  (bigger = better seal)

DT = 5e-4            # simulation time step [s]
FPS = 20             # animation frames per simulated second

assert L >= 2 * PITCH, "foot should hold at least 2 wavelengths"


def rpm_to_omega(N):
    return N * np.pi / 30.0


def N_of_t(t):
    return N_ON if T_ON <= t < T_OFF else 0.0


# ---------------- geometry helpers ----------------
def z_foot(x, phi):
    return A * np.sin(x / q - phi)


def gap_area(a, b, phi):
    """integral_a^b A(1 + sin(x/q - phi)) dx  (per unit width) [m^2]"""
    return A * ((b - a) - q * (np.cos(b / q - phi) - np.cos(a / q - phi)))


def troughs(phi):
    """indices m and positions of troughs strictly inside (0, L).
    sin(x/q - phi) = -1  ->  x_m = q (phi - pi/2 + 2 pi m)"""
    m_lo = int(np.floor((np.pi / 2 - phi) / (2 * np.pi))) + 1
    m_hi = int(np.ceil((L / q - phi + np.pi / 2) / (2 * np.pi))) - 1
    ms = [m for m in range(m_lo, m_hi + 1) if 0 < q * (phi - np.pi / 2 + 2 * np.pi * m) < L]
    return ms, {m: q * (phi - np.pi / 2 + 2 * np.pi * m) for m in ms}


V_CHAMBER = D_S * L_S        # per unit width [m^2]


def pocket_spans(phi):
    """ordered list of (key, x_start, x_end, extra_chamber_area)"""
    ms, xm = troughs(phi)
    spans = [("B", 0.0, xm[ms[0]], V_CHAMBER)]
    for a, b in zip(ms[:-1], ms[1:]):
        spans.append((a, xm[a], xm[b], 0.0))
    spans.append(("F", xm[ms[-1]], L, V_CHAMBER))
    return ms, spans


def volumes(spans, phi):
    return {k: (gap_area(a, b, phi) + extra) * W for k, a, b, extra in spans}


# ---------------- simulation ----------------
phi = 0.0
ms_prev, spans = pocket_spans(phi)
V = volumes(spans, phi)
n = {k: P_AMB * v for k, v in V.items()}          # n = p*V  [Pa m^3], start at ambient

rec_t, rec_force, rec_vx, rec_N, rec_vent = [], [], [], [], []
frames = []                                        # snapshots for animation
vented = 0.0                                       # volume pushed out (at ambient) [m^3]
next_frame = 0.0
t = 0.0
while t <= T_END:
    w = rpm_to_omega(N_of_t(t))
    phi += w * DT
    ms, spans = pocket_spans(phi)
    Vn = volumes(spans, phi)

    # trough left through the front: pocket just behind it merges with the front pocket
    for m in ms_prev:
        if m not in ms and m > max(ms):
            if (m - 1) in n:
                n["F"] += n.pop(m - 1)
    # new trough entered at the back: split the back pocket at its current pressure
    for m in ms:
        if m not in ms_prev and m < min(ms_prev):
            p_b = n["B"] / V["B"]
            n["B"] = p_b * Vn["B"]
            n[m] = p_b * Vn[m]
    # drop any stale keys (safety)
    for k in list(n):
        if k not in Vn:
            n.pop(k)
    V = Vn
    ms_prev = ms

    # one-way front skirt valve
    pF = n["F"] / V["F"]
    if pF > P_AMB:
        vented += (n["F"] - P_AMB * V["F"]) / P_AMB
        n["F"] = P_AMB * V["F"]
    # side-skirt leak and vapour-pressure floor
    for k in n:
        n[k] += (P_AMB * V[k] - n[k]) * DT / TAU_LEAK
        n[k] = max(n[k], P_VAP * V[k])

    # adhesive force = sum (p_amb - p) * footprint
    force = 0.0
    for k, a, b, extra in spans:
        foot_len = (b - a) + (L_S if extra else 0.0)
        force += (P_AMB - n[k] / V[k]) * foot_len * W

    rec_t.append(t)
    rec_force.append(force)
    rec_vx.append(-(1 / q) * A * h * w * np.cos((L / 2) / q - phi))
    rec_N.append(N_of_t(t))
    rec_vent.append(vented)

    if t >= next_frame - 1e-12:
        frames.append((t, phi, [(k, a, b, n[k] / V[k]) for k, a, b, _ in spans]))
        next_frame += 1.0 / FPS
    t += DT

rec_t = np.array(rec_t)
rec_force = np.array(rec_force)
rec_vx = np.array(rec_vx)
rec_N = np.array(rec_N)
rec_vent = np.array(rec_vent)

# ---------------- figure ----------------
fig, axs = plt.subplots(4, 1, figsize=(10, 11),
                        gridspec_kw={"height_ratios": [1.3, 1, 1.2, 0.9]})
fig.suptitle("SnailBot: pocket pressure and adhesive force  (z = A sin(x/q − ωt))")

gauge_min = min(p for _, _, pk in frames for *_, p in pk) - P_AMB
norm = colors.Normalize(vmin=gauge_min / 1e3, vmax=0)
cmap = plt.get_cmap("Blues_r")
xs = np.linspace(0, L, 600)

# 1: cross-section
ax = axs[0]
ax.set_xlim(-L_S * 100 - 0.2, (L + L_S) * 100 + 0.2)
ax.set_ylim(-A * 1e3 - 0.6, A * 1e3 + D_S * 1e3 + 1.0)
ax.axhline(-A * 1e3, color="saddlebrown", lw=3)
foot_line, = ax.plot([], [], "k", lw=1.5)
ax.plot([-L_S * 100, 0], [(-A + D_S) * 1e3] * 2, "k", lw=1.5)
ax.plot([L * 100, (L + L_S) * 100], [(-A + D_S) * 1e3] * 2, "k", lw=1.5)
for xe in (-L_S * 100, (L + L_S) * 100):
    ax.plot([xe, xe], [-A * 1e3, (-A + D_S) * 1e3], "k", lw=3)      # skirt lips
ax.text(-L_S * 100, A * 1e3 + 0.6, "back skirt\n(sealed)", fontsize=8)
ax.text(L * 100 - 0.4, A * 1e3 + 0.6, "front skirt\n(one-way out)", fontsize=8)
ax.set_ylabel("z [mm]")
ax.set_xlabel("x [cm]")
fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="gauge p [kPa]")
pocket_fills = []
title1 = ax.set_title("", fontsize=10)

# 2: pressure along the foot
ax = axs[1]
p_line, = ax.step([], [], where="post", color="royalblue")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlim(axs[0].get_xlim())
ax.set_ylim(gauge_min / 1e3 * 1.05 - 1, 5)
ax.set_ylabel("gauge p [kPa]")
ax.set_xlabel("x [cm]")
ax.set_title("pressure in each pocket (0 = ambient, negative = suction)", fontsize=10)

# 3: adhesive force vs time (compare with proposal Fig. 3)
ax = axs[2]
ax.axvspan(0, T_ON, color="plum", alpha=0.25)
ax.axvspan(T_ON, T_OFF, color="lightsalmon", alpha=0.25)
ax.axvspan(T_OFF, T_END, color="lightblue", alpha=0.35)
for xx, lab in ((T_ON / 2, "A: off"), ((T_ON + T_OFF) / 2, "B: motor on"),
                ((T_OFF + T_END) / 2, "C: off")):
    ax.text(xx, 0.02, lab, transform=ax.get_xaxis_transform(), ha="center", fontsize=9)
ax.plot(rec_t, rec_force, color="steelblue")
ax.set_ylabel("adhesive force [N]")
ax.set_xlim(0, T_END)
cur3 = ax.axvline(0, color="k", lw=0.8)

# 4: input w and output v_x (state-space input/output)
ax = axs[3]
ax.plot(rec_t, rec_vx * 1e3, color="darkorange", label="v_x at mid-foot [mm/s]")
ax.set_ylabel("v_x [mm/s]")
ax.set_xlabel("time [s]")
ax.set_xlim(0, T_END)
ax2 = ax.twinx()
ax2.plot(rec_t, rec_N, color="gray", ls="--", label="motor N [RPM]")
ax2.set_ylabel("N [RPM]")
ax.legend(loc="upper left", fontsize=8)
ax2.legend(loc="upper right", fontsize=8)
cur4 = ax.axvline(0, color="k", lw=0.8)

fig.tight_layout(rect=[0, 0, 1, 0.97])


def update(i):
    global pocket_fills
    t, ph, pk = frames[i]
    foot_line.set_data(xs * 100, z_foot(xs, ph) * 1e3)
    for f in pocket_fills:
        f.remove()
    pocket_fills = []
    xe, ye = [], []
    for k, a, b, p in pk:
        col = cmap(norm((p - P_AMB) / 1e3))
        xx = np.linspace(a, b, 80)
        pocket_fills.append(axs[0].fill_between(xx * 100, -A * 1e3, z_foot(xx, ph) * 1e3,
                                                color=col, lw=0))
        if k == "B":
            a = -L_S
        if k == "F":
            b = L + L_S
        if k in ("B", "F"):
            ca, cb = (-L_S, 0) if k == "B" else (L, L + L_S)
            pocket_fills.append(axs[0].fill_between([ca * 100, cb * 100], -A * 1e3,
                                                    (-A + D_S) * 1e3, color=col, lw=0))
        xe += [a * 100]
        ye += [(p - P_AMB) / 1e3]
    xe.append((L + L_S) * 100)
    ye.append(ye[-1])
    p_line.set_data(xe, ye)
    j = min(int(t / DT), len(rec_force) - 1)
    title1.set_text(f"t = {t:5.2f} s   N = {N_of_t(t):.0f} RPM   "
                    f"force = {rec_force[j]:.1f} N")
    cur3.set_xdata([t, t])
    cur4.set_xdata([t, t])
    return ()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true", help="save pressure_graph.gif")
    args = ap.parse_args()

    on = (rec_t > T_ON) & (rec_t < T_OFF)
    print(f"wave speed q*w        : {q * rpm_to_omega(N_ON) * 1e3:.1f} mm/s")
    print(f"min pocket pressure   : {gauge_min / 1e3:.1f} kPa gauge")
    print(f"force at motor-off    : {rec_force[np.searchsorted(rec_t, T_OFF) - 1]:.1f} N")
    print(f"force at end          : {rec_force[-1]:.1f} N")
    print(f"fluid pushed out      : {rec_vent[-1] * 1e6:.2f} mL (at ambient)")

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / FPS, blit=False)
    if args.save:
        anim.save("pressure_graph.gif", writer=PillowWriter(fps=FPS))
        print("saved pressure_graph.gif")
    else:
        plt.show()
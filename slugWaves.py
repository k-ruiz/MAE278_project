"""
2D slug / snail pedal-wave pump.

The body is a rectangle whose bottom edge (the foot) carries a travelling
sine wave running from tail to head:
  * The TAIL is always flat on the substrate -> sealed, nothing gets in.
  * Toward the head the wave amplitude grows, and the very front of the foot
    has a permanent OPENING (a lip lifted off the ground).
  * Every wave trough touches the substrate (y = 0), so each pocket of
    fluid/air between two troughs is sealed off and gets carried forward
    with the wave, then squeezed out through the front opening.

Blue = fluid in the pockets. Dots = tracer particles riding in the pockets;
they only ever move forward and leave through the head opening.

Run:  python slug_wave.py            -> live animation window
      python slug_wave.py --save     -> also writes slug_wave.gif
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ---------------- parameters ----------------
L = 10.0            # body length
H = 1.5             # body height
A_MAX = 0.6         # max wave lift of the foot (near the head)
N_WAVES = 3.0       # number of wavelengths along the body
WAVE_SPEED = 1.0    # wave cycles per second (waves run tail -> head)
TAIL_FLAT = 0.025    # fraction of body at the tail that stays fully flat/sealed
OPEN_H = 0.35       # height of the opening at the very front of the foot
OPEN_LEN = 0.08     # fraction of body length over which the front lip rises
BODY_SPEED = 0.4    # forward crawling speed of the whole body (units/s)
N_PTS = 500
FPS = 30
CONTACT_TOL = 0.02  # foot points below this height count as "touching"

N_PARTICLES = 220   # tracer particles in the pockets
EXIT_CYCLES = 1.5   # how many wave periods an expelled particle stays visible
OUT_SPEED = 2.0     # speed of expelled fluid away from the head (units/s)

# s = position along the body, 0 = tail, L = head
s = np.linspace(0.0, L, N_PTS)
k = 2 * np.pi * N_WAVES / L          # wavenumber
lam = L / N_WAVES                    # wavelength
omega = 2 * np.pi * WAVE_SPEED
c = omega / k                        # wave speed along the body


def smoothstep(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def envelope(s):
    """0 at the tail (stays sealed), rising smoothly to 1 at the head."""
    u = s / L
    return smoothstep((u - TAIL_FLAT) / (1 - TAIL_FLAT))


def lip(s):
    """Permanent lift at the very front of the foot = the opening."""
    return OPEN_H * smoothstep((s / L - (1 - OPEN_LEN)) / OPEN_LEN)


def foot_height(s, t):
    """Bottom contour. (1 - cos)/2 has minimum exactly 0, so every trough
    touches the ground and seals the pockets; the lip opens the front."""
    phase = k * s - omega * t
    wave = A_MAX * envelope(s) * 0.5 * (1 - np.cos(phase))
    return np.maximum(wave, lip(s))


def head_x(t):
    return BODY_SPEED * t + L


# ---------------- tracer particles ----------------
# Each particle sits at a fixed phase inside a pocket (between two troughs),
# so it rides forward with the wave at speed c, then exits through the front.
rng = np.random.default_rng(0)
# one loop = travel through the body + time outside; must be a whole number of
# wavelengths so a particle that wraps around lands back inside a pocket
CYCLES = int(np.ceil(N_WAVES + EXIT_CYCLES))
p_slot = rng.integers(0, CYCLES, N_PARTICLES)      # which pocket it starts in
p_inpocket = rng.uniform(0.2, 0.8, N_PARTICLES)    # where inside the pocket
p_hfrac = rng.uniform(0.15, 0.85, N_PARTICLES)     # fraction of local gap height
p_jitter = rng.normal(0, 0.04, N_PARTICLES)


def particles(t):
    # Troughs sit where s/lam - WAVE_SPEED*t is a whole number, so a particle
    # at s/lam = slot + inpocket + WAVE_SPEED*t stays at the same spot inside
    # its pocket and travels forward with it at the wave speed c.
    w = (p_slot + p_inpocket + WAVE_SPEED * t) % CYCLES
    sp = w * lam                                    # body coordinate
    x0 = BODY_SPEED * t

    inside = sp <= L
    xs = np.empty(N_PARTICLES)
    ys = np.empty(N_PARTICLES)
    alpha = np.ones(N_PARTICLES)

    # inside the body: ride in the pocket
    si = sp[inside]
    xs[inside] = x0 + si
    ys[inside] = p_hfrac[inside] * foot_height(si, t)

    # expelled: left through the head opening at time te, then drift forward
    out = ~inside
    dt = (sp[out] - L) / c                          # time since exit
    te = t - dt
    # leave the head opening at speed OUT_SPEED, spread out and sink to the ground
    exit_x = head_x(te) + 0.1
    xs[out] = exit_x + (OUT_SPEED + p_jitter[out] * 5) * dt
    ys[out] = np.clip(p_hfrac[out] * OPEN_H * np.exp(-0.8 * dt)
                      + p_jitter[out] * dt, 0.01, None)
    alpha[out] = np.clip(1 - dt / (EXIT_CYCLES / WAVE_SPEED), 0, 1)

    # hide particles sitting in a (nearly) empty pocket near the sealed tail
    visible = ys > 0.03
    return xs, ys, alpha * visible


# ---------------- figure ----------------
fig, ax = plt.subplots(figsize=(13, 3.8))
ax.set_aspect("equal")
ax.set_ylim(-0.4, H + A_MAX + 0.5)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Slug pedal pump: tail sealed, troughs seal pockets, fluid expelled at the head")

ax.axhline(0, color="saddlebrown", lw=3, zorder=0)
body_fill = ax.fill_between([], [], [])
fluid_fill = ax.fill_between([], [], [])
bottom_line, = ax.plot([], [], color="black", lw=1.5)
top_line, = ax.plot([], [], color="black", lw=1.5)
contact_pts, = ax.plot([], [], "o", color="red", ms=3, label="contact / seal")
part_sc = ax.scatter([], [], s=8, color="navy", zorder=5, label="fluid tracers")
head_marker, = ax.plot([], [], ">", color="black", ms=10)
ax.legend(loc="upper right")
time_text = ax.text(0.01, 0.92, "", transform=ax.transAxes)
ax.text(0.01, 0.04, "tail: sealed  |  head: open", transform=ax.transAxes, fontsize=9)


def update(frame):
    global body_fill, fluid_fill
    t = frame / FPS
    x0 = BODY_SPEED * t
    x = x0 + s
    yb = foot_height(s, t)
    yt = np.full_like(s, H + A_MAX)

    body_fill.remove()
    fluid_fill.remove()
    body_fill = ax.fill_between(x, yb, yt, color="olivedrab", alpha=0.85, lw=0)
    fluid_fill = ax.fill_between(x, 0, yb, color="skyblue", alpha=0.6, lw=0)

    bottom_line.set_data(x, yb)
    top_line.set_data(x, yt)
    touching = yb < CONTACT_TOL
    contact_pts.set_data(x[touching], yb[touching])

    px, py, pa = particles(t)
    part_sc.set_offsets(np.column_stack([px, py]))
    part_sc.set_alpha(None)
    rgba = np.zeros((N_PARTICLES, 4))
    rgba[:, 2] = 0.5
    rgba[:, 3] = pa
    part_sc.set_facecolors(rgba)
    part_sc.set_edgecolors("none")

    head_marker.set_data([x[-1] + 0.15], [H + 0.2])
    ax.set_xlim(x0 - 1, x0 + L + 5)          # camera follows, room for outflow
    time_text.set_text(f"t = {t:4.2f} s")
    return body_fill, fluid_fill, bottom_line, top_line, contact_pts, part_sc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true", help="save slug_wave.gif")
    p.add_argument("--seconds", type=float, default=4.0, help="length of saved gif")
    args = p.parse_args()

    if args.save:
        n = int(args.seconds * FPS)
        anim = FuncAnimation(fig, update, frames=n, interval=1000 / FPS, blit=False)
        anim.save("slug_wave.gif", writer=PillowWriter(fps=FPS))
        print("saved slug_wave.gif")
    else:
        anim = FuncAnimation(fig, update, interval=1000 / FPS, blit=False,
                             cache_frame_data=False)
        plt.show()
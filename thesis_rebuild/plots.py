"""Training figures for the three curriculum seeds. Output: figures/*.png and *.pdf"""
import csv, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
SEEDS = [1, 2, 3]
COL = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}
LS = {1: "-", 2: "--", 3: "-."}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})

def episodes(s):
    r = list(csv.DictReader(open(f"{HERE}/runs/seed{s}/episodes.csv")))
    return {k: np.array([float(x[k]) if x[k] != "" else np.nan for x in r]) for k in r[0]}

def transitions(s):
    return [(int(x["total_episodes"]), int(x["to_stage"]))
            for x in csv.DictReader(open(f"{HERE}/runs/seed{s}/stage_transitions.csv"))]

def scalars(s, tag):
    f = glob.glob(f"{HERE}/runs/seed{s}/tensorboard/*/events*")[0]
    ea = EventAccumulator(f, size_guidance={"scalars": 0}); ea.Reload()
    ev = ea.Scalars(tag)
    return np.array([e.step for e in ev]), np.array([e.value for e in ev])

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png"); fig.savefig(f"{OUT}/{name}.pdf"); plt.close(fig)

E = {s: episodes(s) for s in SEEDS}
# the success window is emptied at each stage change; hide the first 20 episodes of a stage,
# where the rate is computed from too few episodes to be meaningful
for s in SEEDS:
    st = E[s]["stage"]; n = np.zeros(len(st))
    for i in range(len(st)):
        n[i] = 1 if i == 0 or st[i] != st[i - 1] else n[i - 1] + 1
    last = np.append(st[1:] != st[:-1], False)  # the window is already empty when this row is logged
    E[s]["window_success_rate"] = np.where((n < 20) | last, np.nan, E[s]["window_success_rate"])
T = {s: transitions(s) for s in SEEDS}

# Figure 1: success rate (the 100-episode window used by the curriculum) and stage, from episode 0
fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True, height_ratios=[3, 1.3])
for s in SEEDS:
    ax[0].plot(E[s]["episode"], 100 * E[s]["window_success_rate"], color=COL[s], ls=LS[s], lw=1.2, label=f"Seed {s}")
    ax[1].step(E[s]["episode"], E[s]["stage"], where="post", color=COL[s], ls=LS[s], lw=1.4, label=f"Seed {s}")
ax[0].set_ylabel("Success rate over the last\n100 episodes of the stage (%)"); ax[0].set_ylim(0, 100)
ax[0].legend(ncol=3, loc="lower right")
ax[1].set_ylabel("Curriculum stage"); ax[1].set_yticks([1, 2, 3, 4, 5]); ax[1].set_xlabel("Training episode")
ax[1].set_xlim(0, 4360)
save(fig, "fig_success_and_stage")

# Figure 2: per-seed success with stage boundaries (small multiples)
fig, ax = plt.subplots(3, 1, figsize=(6.5, 6.2), sharex=True, sharey=True)
for a, s in zip(ax, SEEDS):
    a.plot(E[s]["episode"], 100 * E[s]["window_success_rate"], color=COL[s], lw=1.2)
    edges = [0] + [t for t, _ in T[s]] + [4360]
    for i, (t, st) in enumerate(T[s]):
        a.axvline(t, color="#52514e", lw=0.7, ls=":")
    for i in range(5):
        a.text((edges[i] + edges[i + 1]) / 2, 4, f"Stage {i + 1}" if i == 4 else f"S{i + 1}",
               ha="center", va="bottom", fontsize=8, color="#52514e")
    a.set_ylim(0, 100); a.set_ylabel("Success rate (%)"); a.set_title(f"Seed {s}", loc="left", fontsize=9)
ax[-1].set_xlabel("Training episode"); ax[-1].set_xlim(0, 4360)
save(fig, "fig_success_per_seed")

# Figure 3: actor loss, critic loss, entropy coefficient
fig, ax = plt.subplots(3, 1, figsize=(6.5, 6.4), sharex=True)
for tag, a, lab in [("train/actor_loss", ax[0], "Actor loss"), ("train/critic_loss", ax[1], "Critic loss"),
                    ("train/ent_coef", ax[2], "Entropy coefficient α")]:
    for s in SEEDS:
        x, y = scalars(s, tag)
        a.plot(x / 1e6, y, color=COL[s], ls=LS[s], lw=1.1, label=f"Seed {s}")
    a.set_ylabel(lab)
ax[1].set_yscale("log"); ax[2].set_yscale("log")
ax[0].legend(ncol=3, loc="best"); ax[2].set_xlabel("Training timesteps (millions)"); ax[2].set_xlim(0, 1.308)
save(fig, "fig_losses_alpha")

# Figure 4: final distance and alignment (rolling mean of 100 episodes)
def roll(y, n=100):
    y = np.where(np.isnan(y), 0, y); c = np.cumsum(np.insert(y, 0, 0))
    return np.array([(c[i + 1] - c[max(0, i + 1 - n)]) / min(i + 1, n) for i in range(len(y))])
fig, ax = plt.subplots(3, 1, figsize=(6.5, 6.2), sharex=True)
for s in SEEDS:
    ax[0].plot(E[s]["episode"], roll(E[s]["final_distance"]), color=COL[s], ls=LS[s], lw=1.1, label=f"Seed {s}")
    ax[1].plot(E[s]["episode"], roll(E[s]["final_alignment"]), color=COL[s], ls=LS[s], lw=1.1)
    ax[2].plot(E[s]["episode"], 100 * roll(E[s]["visible_fraction"]), color=COL[s], ls=LS[s], lw=1.1)
ax[0].axhline(0.35, color="#52514e", lw=0.7, ls=":"); ax[0].text(4340, 0.355, "0.35 m threshold", ha="right", fontsize=8, color="#52514e")
ax[1].axhline(0.5, color="#52514e", lw=0.7, ls=":"); ax[1].text(4340, 0.51, "0.5 threshold", ha="right", fontsize=8, color="#52514e")
ax[0].set_ylabel("Final distance (m)"); ax[1].set_ylabel("Final alignment"); ax[2].set_ylabel("Timesteps with target\nvisible (%)")
ax[0].legend(ncol=3, loc="upper right"); ax[2].set_xlabel("Training episode (mean of last 100)"); ax[2].set_xlim(0, 4360)
save(fig, "fig_distance_alignment_visibility")

for s in SEEDS:
    x, y = scalars(s, "train/ent_coef"); xa, ya = scalars(s, "train/critic_loss")
    print(f"seed{s} alpha start {y[0]:.3f} min {y.min():.4f} end {y[-1]:.4f} | critic first {ya[:5].mean():.2f} last {ya[-20:].mean():.2f} | transitions {T[s]}")

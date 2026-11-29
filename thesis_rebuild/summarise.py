"""Collect every evaluation into results_summary.csv (success rate with a 95% Wilson interval)."""
import csv, glob, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in sorted(glob.glob(f"{HERE}/evals/*/episodes.csv")):
    n = os.path.basename(os.path.dirname(f))
    r = list(csv.DictReader(open(f)))
    if not r or n.startswith(("screenshots", "targetsize")): continue
    s = np.array([int(x["success"]) for x in r]); v = np.array([int(x["final_visible"]) for x in r])
    d = np.array([float(x["final_distance"]) for x in r]); a = np.array([float(x["final_alignment"]) for x in r])
    k, p, z = len(s), s.mean(), 1.96
    c = (p + z * z / (2 * k)) / (1 + z * z / k); h = z * np.sqrt(p * (1 - p) / k + z * z / (4 * k * k)) / (1 + z * z / k)
    rows.append([n, k, f"{100*p:.1f}", f"{100*(c-h):.1f}", f"{100*(c+h):.1f}", f"{100*(1-v.mean()):.1f}",
                 f"{100*(d>=0.35).mean():.1f}", f"{100*(a<=0.5).mean():.1f}", f"{d.mean():.3f}", f"{a.mean():.3f}"])
hdr = ["evaluation", "episodes", "success_%", "ci95_low_%", "ci95_high_%", "final_not_visible_%",
       "final_distance_over_0.35m_%", "final_alignment_under_0.5_%", "mean_final_distance_m", "mean_final_alignment"]
with open(f"{HERE}/results_summary.csv", "w", newline="") as f:
    csv.writer(f).writerows([hdr] + rows)
for r in rows: print("  ".join(f"{x:>8}" if i else f"{x:18}" for i, x in enumerate(r)))

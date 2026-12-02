"""Collect every saved metric into one long CSV plus report-ready tables.

Reads (all under outputs/):
  <v>_<run>/metrics_recon.json                              PSNR / PSNR-object / SSIM / LPIPS
  <v>_<run>/videos/novel_motion_cmp/<edit>.metrics[_masked].json   T-LPIPS / Flow-Warp / KVD
  <v>_fixed/videos/blend_<variant>/<edit>.metrics[_masked].json    same, per blending variant
  <v>_fixed/videos/blend_<variant>/<edit>_seam.json         seam gap / torn / stretch / floaters
  report_metrics/rigidity_*.json                            stretch + rigid-fit (scripts/rigidity_metrics.py)
  <v>_<run>/bone_stability.txt, yoga2_motion/unify_all_epochs.txt   bone stability (ARI, bone count)

Writes:
  outputs/report_metrics/summary.csv   one row per (video, run, variant, edit, group, metric, value)
  outputs/report_metrics/tables.md     the tables for the report (edit metrics averaged over edits)

Usage:  python scripts/collect_metrics.py
"""

import csv
import glob
import json
import os
import os.path as osp
import re

import numpy as np

ROOT = osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), "outputs")
OUT = osp.join(ROOT, "report_metrics")
VIDEOS = ["yoga2", "turtle", "car"]
RUNS = ["baseline", "ours", "motion", "fixed"]
VARIANTS = ["hard", "soft", "soft4"]

rows = []


def add(video, run, variant, edit, group, metric, value):
    rows.append(dict(video=video, run=run, variant=variant, edit=edit, group=group,
                     metric=metric, value=value))


def load(p):
    with open(p) as f:
        return json.load(f)


def edit_metrics(video, run, variant, folder):
    for p in sorted(glob.glob(osp.join(folder, "*.metrics*.json"))):
        name = osp.basename(p)
        edit = name.split(".metrics")[0]
        group = "edit_masked" if name.endswith("_masked.json") else "edit_full"
        for which, d in load(p).items():  # captured / edited
            for k, v in d.items():
                add(video, run, variant, edit, group, f"{k}_{which}", v)


for v in VIDEOS:
    for r in RUNS:
        d = osp.join(ROOT, f"{v}_{r}")
        if not osp.isdir(d):
            continue
        p = osp.join(d, "metrics_recon.json")
        if osp.exists(p):
            for k, val in load(p)["summary"].items():
                if k in ("psnr", "psnr_obj", "ssim", "lpips"):
                    add(v, r, "", "", "recon", k, val)
        edit_metrics(v, r, "hard", osp.join(d, "videos", "novel_motion_cmp"))
        # bone stability: ARI between the last two re-discoveries
        p = osp.join(d, "bone_stability.txt")
        if osp.exists(p) and r != "fixed":  # fixed freezes its bones (ARI = 1 by construction)
            pairs = re.findall(r"^\s*(\d+) -> (\d+)\s+\d+\s+([\d.]+)\s+(\d+)%", open(p).read(), re.M)
            if pairs:
                a, b, ari, matched = pairs[-1]
                add(v, r, "", f"{a}->{b}", "bone_stability", "ari_last", float(ari))
                add(v, r, "", f"{a}->{b}", "bone_stability", "matched_pct_last", float(matched))
                add(v, r, "", "", "bone_stability", "ari_mean_consecutive",
                    float(np.mean([float(x[2]) for x in pairs])))
    for var in VARIANTS:
        folder = osp.join(ROOT, f"{v}_fixed", "videos", f"blend_{var}")
        edit_metrics(v, "fixed", var, folder)
        for p in sorted(glob.glob(osp.join(folder, "*_seam.json"))):
            edit = osp.basename(p)[:-len("_seam.json")]
            s = load(p)
            for k in ("seam_pairs", "seam_gap_median", "seam_gap_p90", "seam_torn_pct",
                      "floaters_edited", "floaters_captured", "identity_max_err"):
                add(v, "fixed", var, edit, "seam", k, s[k])
            for k in ("seam_stretch_edited", "seam_stretch_captured",
                      "within_stretch_edited", "within_stretch_captured"):
                add(v, "fixed", var, edit, "seam", k + "_median", s[k][0])
                add(v, "fixed", var, edit, "seam", k + "_gt20pct", s[k][1])

for p in sorted(glob.glob(osp.join(OUT, "rigidity_*.json"))):
    d = load(p)
    for name, r in d["runs"].items():
        run, ep = name.split("@")
        add(d["video"], run, "", f"epoch{ep}", "rigidity", "bones", r["bones"])
        for part in ("within_bone", "across_bone", "all"):
            for k in ("median", "frac_gt_20pct"):
                add(d["video"], run, "", f"epoch{ep}", "rigidity", f"stretch_{part}_{k}",
                    r["stretch"][part][k])
        add(d["video"], run, "", f"epoch{ep}", "rigidity", "rigid_fit_all_bones",
            r["rigid_fit"]["all_bones_rms_frac"])
        add(d["video"], run, "", f"epoch{ep}", "rigidity", "rigid_fit_one_bone",
            r["rigid_fit"]["one_bone_rms_frac"])

p = osp.join(ROOT, "yoga2_motion", "unify_all_epochs.txt")
if osp.exists(p):
    for ep, n in re.findall(r"epoch (\d+) .*after connectivity: (\d+) bones", open(p).read()):
        add("yoga2", "motion", "", f"epoch{ep}", "bone_count", "bones", int(n))

os.makedirs(OUT, exist_ok=True)
with open(osp.join(OUT, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


# ---------------------------------------------------------------- tables
def get(video, run, group, metric, variant="", edit=None):
    vals = [r["value"] for r in rows if r["video"] == video and r["run"] == run
            and r["group"] == group and r["metric"] == metric and r["variant"] == variant
            and (edit is None or r["edit"] == edit)]
    return float(np.mean(vals)) if vals else None


def fmt(x, spec):
    return "–" if x is None else format(x, spec)


def table(head, body):
    s = "| " + " | ".join(head) + " |\n|" + "|".join("---" for _ in head) + "|\n"
    return s + "".join("| " + " | ".join(r) + " |\n" for r in body)


md = ["# Report metrics\n", "Generated by `scripts/collect_metrics.py`; raw values in `summary.csv`.\n",
      "Runs: **baseline** = plain Shape of Motion; **ours** = TV + weight bones + joints; "
      "**motion** = bones re-discovered from motion during training (ablation, yoga2 only); "
      "**fixed** = ours resumed at epoch 400 with the epoch-400 bones frozen and the rigidity term on.\n"]

# ---- paper-windmill (iPhone dataset): motivation + ground-truth check
WM = [("baseline", "long_baseline", "plain SoM, 500 ep"), ("tv0.1", "long_tv0.1", "+ TV on weights, 500 ep"),
      ("tv0.1_joint", "long_tv0.1_joint", "+ TV + joints (ours), 500 ep"),
      ("ours_cont", "long_cont", "ours + 100 ep (control), 600 ep"),
      ("fixed", "long_fixed", "ours + 100 ep frozen bones + rigidity, 600 ep")]
GT = [("mean 3D tracking EPE", "epe3d"), ("mean 3D tracking PCK (5cm)", "pck3d_5cm"),
      ("mean 2D tracking AJ", "aj2d"), ("mean NV mPSNR", "nv_mpsnr"), ("mean NV mSSIM", "nv_mssim"),
      ("mean NV mLPIPS", "nv_mlpips")]
wm_body = []
for run, d, desc in WM:
    ev, an = osp.join(ROOT, f"{d}_eval.txt"), osp.join(ROOT, d, "analysis.txt")
    if not (osp.exists(ev) and osp.exists(an)):
        continue
    txt, atxt = open(ev).read(), open(an).read()
    vals = {}
    for key, m in GT:
        x = re.findall(re.escape(key) + r":\s*([\d.]+)", txt)
        if x:
            vals[m] = float(x[-1])
            add("windmill", run, "", "", "groundtruth", m, vals[m])
    rg = re.findall(r"rigidity \(kNN @ frame (\d+)\): median std/mean=([\d.]+)\s+>20%: ([\d.]+)%", atxt)
    for fr, med, gt20 in rg:
        add("windmill", run, "", f"frame{fr}", "knn_stretch", "median", float(med))
        add("windmill", run, "", f"frame{fr}", "knn_stretch", "frac_gt_20pct", float(gt20) / 100)
    if len(vals) == len(GT) and rg:
        wm_body.append([run, desc, rg[0][1], rg[0][2] + "%", rg[-1][2] + "%", f"{vals['epe3d']:.4f}",
                        f"{vals['pck3d_5cm']:.3f}", f"{vals['aj2d']:.3f}", f"{vals['nv_mpsnr']:.2f}",
                        f"{vals['nv_mssim']:.3f}", f"{vals['nv_mlpips']:.3f}"])
with open(osp.join(OUT, "summary.csv"), "w", newline="") as f:  # rewrite with the windmill rows
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

md.append("\n## 0. Motivation and ground-truth check: paper-windmill (iPhone dataset)\n")
md.append("The pinwheel head is ONE rigid body spinning on a fixed axle. Stretch = median std/mean of the "
          "distance between kNN neighbours (all opaque fg Gaussians) over time; '>20%' = share of neighbour "
          "pairs whose distance varies by more than 20%. Ground truth (held-out cameras, annotated 3D/2D "
          "tracks) from scripts/evaluate_iphone.py.\n\n")
md.append(table(["run", "what", "stretch ↓", ">20% (fr 0)", ">20% (fr 138)", "3D EPE ↓", "3D PCK 5cm ↑",
                 "2D AJ ↑", "novel-view PSNR ↑", "NV SSIM ↑", "NV LPIPS ↓"], wm_body))
wr = [x for x in rows if x["video"] == "windmill" and x["group"] == "rigidity"]
if wr:
    md.append("\nSame bones on every model (bones found on ours@500):\n\n")
    body = []
    for r, ep in [("baseline", "500"), ("ours", "500"), ("ours", "600"), ("fixed", "600")]:
        g = lambda m: get("windmill", r, "rigidity", m, edit=f"epoch{ep}")  # noqa: E731
        if g("bones") is None:
            continue
        body.append([f"{r}@{ep}", fmt(g("bones"), ".0f"), fmt(g("stretch_within_bone_median"), ".3f"),
                     fmt(g("stretch_within_bone_frac_gt_20pct") * 100, ".1f") + "%",
                     fmt(g("rigid_fit_all_bones") * 100, ".1f") + "%"])
    md.append(table(["model", "bones", "stretch within ↓", "within >20%", "rigid-fit ↓"], body))

md.append("\n## 1. Reconstruction (epoch 500, all training frames)\n")
body = []
for v in VIDEOS:
    for r in RUNS:
        if get(v, r, "recon", "psnr") is None:
            continue
        body.append([v, r] + [fmt(get(v, r, "recon", m), f) for m, f in
                              [("psnr", ".2f"), ("psnr_obj", ".2f"), ("ssim", ".3f"), ("lpips", ".3f")]])
md.append(table(["video", "run", "PSNR ↑", "PSNR object ↑", "SSIM ↑", "LPIPS ↓"], body))

md.append("\n## 2. Rigidity on the same bones (epoch-400 bones of ours, transferred to baseline / motion)\n")
md.append("Stretch = median std/mean of neighbour distance over time (0 = rigid). "
          "Rigid-fit = RMS residual of one rigid motion per bone, % of object size.\n\n")
body = []
for v in VIDEOS:
    for r, ep in [("baseline", "500"), ("ours", "400"), ("ours", "500"), ("motion", "500"), ("fixed", "500")]:
        e = f"epoch{ep}"
        if get(v, r, "rigidity", "bones", edit=e) is None:
            continue
        g = lambda m: get(v, r, "rigidity", m, edit=e)  # noqa: E731
        body.append([v, f"{r}@{ep}", fmt(g("bones"), ".0f"),
                     fmt(g("stretch_within_bone_median"), ".3f"),
                     fmt(g("stretch_within_bone_frac_gt_20pct") * 100, ".1f") + "%",
                     fmt(g("stretch_across_bone_median"), ".3f"),
                     fmt(g("rigid_fit_all_bones") * 100, ".1f") + "%",
                     fmt(g("rigid_fit_one_bone") * 100, ".1f") + "%"])
md.append(table(["video", "model", "bones", "stretch within ↓", "within >20%", "stretch across",
                 "rigid-fit ↓", "1-bone fit"], body))

for group, title in [("edit_masked", "object-only (masked)"), ("edit_full", "full frame")]:
    md.append(f"\n## 3{'a' if group == 'edit_masked' else 'b'}. Novel-motion edits, {title} — "
              "same bones and edits on every model, mean over edits\n")
    body = []
    for v in VIDEOS:
        for r in RUNS:
            x = get(v, r, group, "t_lpips_edited", "hard")
            if x is None:
                continue
            body.append([v, r, fmt(x, ".4f"), fmt(get(v, r, group, "flow_warp_edited", "hard"), ".4f"),
                         fmt(get(v, r, group, "kvd_edited", "hard"), ".1f"),
                         fmt(get(v, r, group, "t_lpips_captured", "hard"), ".4f")])
    md.append(table(["video", "run", "T-LPIPS ↓", "Flow-Warp ↓", "KVD ↓", "T-LPIPS (unedited)"], body))

md.append("\n## 4. Soft boundary blending (fixed model), mean over edits\n")
md.append("Torn = share of seam neighbour pairs whose gap opens by > 2% of object size. "
          "Seam stretch of the unedited video given for reference.\n\n")
body = []
for v in VIDEOS:
    for var in VARIANTS:
        g = lambda m, grp="seam": get(v, "fixed", grp, m, var)  # noqa: E731
        if g("seam_torn_pct") is None:
            continue
        body.append([v, var, fmt(g("seam_gap_median") * 100, ".2f") + "%",
                     fmt(g("seam_torn_pct") * 100, ".0f") + "%",
                     fmt(g("seam_stretch_edited_median"), ".3f"),
                     fmt(g("seam_stretch_captured_median"), ".3f"),
                     fmt(g("within_stretch_edited_median"), ".3f"),
                     fmt(g("floaters_edited"), ".0f"),
                     fmt(g("identity_max_err"), ".0e"),
                     fmt(g("t_lpips_edited", "edit_masked"), ".4f"),
                     fmt(g("flow_warp_edited", "edit_masked"), ".4f"),
                     fmt(g("kvd_edited", "edit_masked"), ".1f")])
md.append(table(["video", "blend", "seam gap ↓", "torn ↓", "seam stretch", "(unedited)",
                 "within stretch", "floaters", "identity err", "T-LPIPS (mask)", "Flow-Warp (mask)",
                 "KVD (mask)"], body))

md.append("\n## 5. Bone stability during training (ARI between successive bone re-discoveries, 1 = identical)\n")
body = []
for v in VIDEOS:
    for r in ("ours", "motion"):
        last = [x for x in rows if x["video"] == v and x["run"] == r and x["metric"] == "ari_last"]
        if not last:
            continue
        body.append([v, r, fmt(get(v, r, "bone_stability", "ari_mean_consecutive"), ".2f"),
                     f"{last[0]['value']:.2f} ({last[0]['edit']})",
                     fmt(get(v, r, "bone_stability", "matched_pct_last"), ".0f") + "%"])
    body.append([v, "fixed", "–", "1.00 (bones frozen)", "100%"])
md.append(table(["video", "run", "mean ARI", "last ARI", "last matched"], body))
counts = [(x["edit"][5:], int(x["value"])) for x in rows if x["group"] == "bone_count"]
if counts:
    md.append("\nyoga2 motion run, bone count per re-discovery: "
              + ", ".join(f"ep {e}: {n}" for e, n in counts) + "\n")

with open(osp.join(OUT, "tables.md"), "w") as f:
    f.write("".join(md))
print(f"{len(rows)} rows -> {OUT}/summary.csv, tables -> {OUT}/tables.md")

#!/usr/bin/env python3
import json
import glob
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "gravity_identification"
for jp in sorted(ROOT.glob("*_compensation_model_auto_*.json")):
    d = json.loads(jp.read_text(encoding="utf-8"))
    npz = jp.with_suffix(".npz")
    z = np.load(npz)
    g = z["goal_magnitude_deg"]
    signs = z["direction_sign"]
    poses = z["pose_index"]
    ctx = z["context_all_deg"][:, z["context_indices"]]
    print("===", jp.name, "===")
    print(" joint:", d.get("joint"), "curves:", d.get("curves"))
    print(" goal_mag samples:", sorted({float(x) for x in np.unique(np.round(g, 3))}))
    print(" signs:", sorted({int(s) for s in signs}), "pose_ids:", sorted({int(p) for p in poses}))
    print(
        " context ID2/3/4 approx range:",
        np.round(ctx.min(axis=0), 1).tolist(),
        "→",
        np.round(ctx.max(axis=0), 1).tolist(),
    )
    cvs = d.get("cross_validation") or []
    if cvs:
        maes = [c["mae_deg"] for c in cvs]
        print(
            " CV MAE mean:",
            round(float(np.mean(maes)), 3),
            "sign_acc mean:",
            round(float(np.mean([c["sign_accuracy"] for c in cvs])), 3),
        )

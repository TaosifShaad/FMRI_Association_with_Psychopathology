#!/usr/bin/env python3
"""Independent audit of the A10 connectivity source table vs the corrected Stage 5A loader output (no refitting)."""
import csv, json, hashlib, sys
from collections import Counter, defaultdict
import numpy as np
import argparse

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--atlas-plan", required=True)
    parser.add_argument("--stage5a-result", required=True)
    args = parser.parse_args()
    SRC, PLAN, RES = args.source, args.atlas_plan, args.stage5a_result
    REPS = {"reho": ["reho"], "fc6": ["visual", "somatomotor", "dorsal_attention", "ventral_attention", "frontoparietal", "default_mode"]}
    labels = json.load(open(PLAN))["atlas_labels"]
    npz = np.load(RES + "/checkpoint/compact_features.npz", allow_pickle=True)
    ids = [str(x) for x in npz["ids"]]; idset = set(ids)
    out, checks = [], []
    def chk(n, ok, d=""): checks.append((n, "PASS" if ok else "FAIL", str(d)))
    keys = Counter(); conds = Counter(); src = {}; regions = defaultdict(set)
    with open(SRC) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            conds[(r["representation"], r["condition"])] += 1
            if r["participant_id"] not in idset: continue
            k = (r["participant_id"], r["representation"], r["condition"], r["region"])
            keys[k] += 1
            regions[k[:3]].add(r["region"])
            if r["condition"] in ("rest", "movie"):
                src[k] = r
    dup = sum(1 for v in keys.values() if v > 1)
    chk("key_uniqueness_pid_rep_cond_region", dup == 0, f"{len(keys)} keys, {dup} duplicated")
    cond_set = sorted({c for _, c in conds})
    chk("source_condition_values_inventoried", True, cond_set)
    allreps = ["reho"] + REPS["fc6"] + ["limbic"]
    bad = [g for g, s in regions.items() if s != set(labels)]
    chk("exact_63_atlas_labels_every_group", not bad and all(len(s) == 63 for s in regions.values()), f"{len(regions)} groups, {len(bad)} mismatched")
    need = [(p, rep, c) for p in ids for name in REPS for rep in REPS[name] for c in ("rest", "movie")]
    chk("all_required_rest_movie_groups_present", all(g in regions for g in need), f"{len(need)} groups")
    def fv(x):
        return float(x) if x not in ("", "nan", "NaN") else np.nan
    # independent reconstruction
    mx = 0.0; nan_mis = 0; n_cmp = 0
    for name, reps in REPS.items():
        M = npz[name]
        E = np.full_like(M, np.nan)
        for i, p in enumerate(ids):
            for ci, c in enumerate(("rest", "movie")):
                for k, rep in enumerate(reps):
                    for j, lab in enumerate(labels):
                        r = src[(p, rep, c, lab)]
                        v, o = float(r["valid_voxels"]), float(r["original_voxels"])
                        if v >= 10 and v >= 0.5 * o:
                            E[2 * i + ci, 126 * k + j] = fv(r["mean"]); E[2 * i + ci, 126 * k + 63 + j] = fv(r["rms"])
        fin = np.isfinite(E)
        nan_mis += int((fin != np.isfinite(M)).sum())
        d = np.abs(E[fin] - M[fin]); mx = max(mx, float(d.max() / max(1, np.abs(E[fin]).max())))
        n_cmp += int(fin.sum())
        out.append((name, M.shape, int(fin.sum()), float(d.max())))
    chk("reconstruction_matches_loader_values", mx < 1e-12 and nan_mis == 0, f"{n_cmp} values; max abs diff {[o[3] for o in out]}; eligibility mismatches {nan_mis}")
    RH = npz["reho"]
    def fv(x):
        return float(x) if x not in ("", "nan", "NaN") else np.nan
    rest_ok = all((not np.isfinite(RH[2 * i, j])) or abs(RH[2 * i, j] - fv(src[(p, "reho", "rest", labels[j])]["mean"])) < 1e-12
                  for i, p in enumerate(ids) for j in range(63))
    chk("rest_slots_contain_rest_rows_only", rest_ok, "every reho Rest mean equals the source condition=rest value")
    chk("derived_conditions_excluded", nan_mis == 0 and mx < 1e-12, "only condition in {rest, movie} reproduces the loader matrix")
    for c in checks: print("\t".join(c))
    print("SHAPES", out)
    print("CONDITION_COUNTS", dict(conds))

if __name__ == "__main__":
    main()

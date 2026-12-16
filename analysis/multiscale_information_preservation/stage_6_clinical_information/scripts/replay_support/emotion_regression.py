#!/usr/bin/env python3
"""Frozen development-cohort anatomical PCA–ridge validation on Fir."""
import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import asdict, dataclass, replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import scipy
from scipy.stats import spearmanr
import sklearn
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


TARGET = "externalizing"
INPUT_TYPE = "E9_movie_psc_sd_positive_negative"
COHORT = "common_390"
N_SUBJECTS = None
TARGETS = ("externalizing", "internalizing")
PCA_COMPONENTS = (8, 16, 24, 32, 64)
RIDGE_ALPHAS = (.01, .1, 1, 10, 100, 1000)
NUISANCE_ALPHAS = (.01, .1, 1, 10, 30, 100, 300, 1000, 3000, 10000)
BOOTSTRAPS = 5000
SEED = 419730
TOL = 1e-10
DENOMINATOR_MIN = 1e-8
DENOMINATOR_PERCENTILE = 1
BROAD = ("P", "N")
SPECIFIC = ("H", "A", "X")
ALL_EMOTIONS = BROAD + SPECIFIC
BLOCKS = dict(S_M="movie_psc_sd", S_R="rest_psc_sd", M="whole_movie", R="whole_rest",
              P="positive", N="negative", H="happy", A="anger", X="excited")
EXPECTED = dict(zip(ALL_EMOTIONS, (434, 436, 445, 434, 408)))
FAMILIES = ("temporal", "smooth", "sensory")
STATS = ["spatial_mean", "spatial_rms"]
PRODUCTION = Path("scripts/preprocessing/stage_3/emotion_aware/results/emotion_production_v01/8855623")
CNN = Path("models/cnn_isc")
ANATOMY = CNN / "results/stage4_anatomical_regression_investigation_report.md"
TEMPORAL = CNN / "results/stage4_regional_temporal_dynamics_investigation_report.md"
RGB = CNN / "results/stage4_rgb_predictive_investigation_report.md"
ADAPTER = CNN / "config/development_manifest.json"
FROZEN = Path("metadata/stage4_predictive_benchmark_v01.json")
ATLAS_PLAN = Path("scripts/preprocessing/stage_3/ISC/results/isc_production_exp/7793951/frozen/plan.json")
MOTION = Path("metadata/fmri_motion_qc_stage2_v01.csv")
PHENOTYPE = Path("data/HBN_BIDS/study-HBN_desc-participants.tsv")
PRODUCTION_HASHES = {
    "report.md": "8ca967e24736df11767b6da80a94b5b7e40421922d8628309f0c8770e708fc87",
    "anatomical_features.tsv": "dbb42466f0002cedc588683a163c2633e3f4d11f4069c5cbe4d7d64aa306deb9",
    "control_features.tsv": "b4a2e891076dd72a49b354e0cb2427d2f56c38af3e24295192103d750f2d5c8e",
    "participant_accounting.tsv": "edced20bd3a17bcbd38e911c0c59d3f04b80e16effd8dff324acd98cf5116226",
    "representation_manifest.tsv": "d7890fba8d8cb8e080fa47170f7c344fa37851deaaabd396eccf21647b938dac",
    "numerical_qc.tsv": "b5cfc07b08a57106a6575a82e543ae2f9ab524390f735ac4404b9279bba00840",
    "config.json": "86be16bc774c96be2cd19cd7d0023562fa692e2d2e3adb143a5b6d160ae06c85",
    "completion.json": "b30810d69fac479a2dd558e45535a875c7f5edf1dd7fb9b83d3f70b39f6b3d4a",
}
SOURCE_HASHES = {
    ANATOMY: "e5c4f0c1c026744356babc30fee801ffe5358d3376ee283cbc3cce65c993589e",
    TEMPORAL: "1af121f92670b56f843bb6cd1819b9e719804ba48600a4021372ce39af234598",
    RGB: "af768ed6d23267892b65c47c01760890d1207385389d31fa631b438ce5348a09",
    ADAPTER: "8672dd12ce9e5c936716a1b9934cfb7c160359483b73f2bca3671b1e6d4e1c2e",
}
BASELINES = ("B0", "B1", "E0", "B3", "B4", "B5", "B6", "B7", "B8")
MAX_FIXED = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E9", "E10")
MAX_FAMILIES = ("signed modulation", "absolute modulation", "relative modulation",
                "contrast", "reconfiguration", "reconfiguration fusion")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def table(path, rows, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, sep="\t")


def order(values):
    return sorted(values)


def archived_section(path, title, language):
    text = path.read_text()
    marker = "\n### " + title + "\n\n````" + language + "\n"
    start = text.index(marker) + len(marker)
    return text[start:text.index("\n````", start)]


@dataclass(frozen=True)
class Spec:
    id: str
    name: str
    family: str
    terms: tuple
    refs: tuple = ()
    balanced: bool = False
    nuisance: str = ""
    residual: bool = False
    counterpart: str = ""
    control_family: str = ""

    @property
    def input_type(self):
        return f"{self.id}_{self.name}"

    @property
    def width(self):
        return 126 * len(self.terms)

    @property
    def blocks(self):
        return set().union(*(set(term[1:]) for term in self.terms))

    @property
    def definition(self):
        result = []
        for op, a, *other in self.terms:
            if op == "raw":
                result.append(a)
                continue
            b = other[0]
            result.append({"signed": f"{a} - {b}", "abs": f"abs({a} - {b})",
                           "relative": f"({a} - {b}) / safe({b})"}[op])
        return " + ".join(result + ([self.nuisance] if self.nuisance else [])) or "Outer-training mean"


def raw(*blocks):
    return tuple(("raw", a) for a in blocks)


def registry():
    specs = {}

    def add(key, name, family, terms=(), refs=(), **kwargs):
        require(key not in specs, key)
        specs[key] = Spec(key, name, family, terms, refs, **kwargs)

    add("B0", "training_mean", "baseline")
    for key, name, terms in [
        ("B1", "rest_psc_sd", raw("S_R")),
        ("E0", "movie_psc_sd", raw("S_M")),
        ("B3", "rest_movie_psc_sd", raw("S_R", "S_M")),
        ("B4", "signed_psc_sd_change", (("signed", "S_M", "S_R"),)),
        ("B5", "absolute_psc_sd_change", (("abs", "S_M", "S_R"),)),
        ("B6", "whole_movie_rms", raw("M")), ("B7", "whole_rest_rms", raw("R")),
        ("B8", "absolute_whole_run_rms_change", (("abs", "M", "R"),)),
    ]:
        add(key, name, "baseline", terms, ("B0",))
    for i, a in enumerate(ALL_EMOTIONS, 1):
        add(f"E{i}", f"{BLOCKS[a]}_rms", "individual amplitude", raw(a), ("E0", "B6", "B0"))
    for i, (emotions, name) in enumerate(zip((BROAD, SPECIFIC, ALL_EMOTIONS),
                                              ("positive_negative", "happy_anger_excited", "all_five_emotions"))):
        add(f"E{i+6}", name, "amplitude combination", raw(*emotions), ("E0", "B6", "B0"))
        fuse_name = ("positive_negative", "specific_emotions", "all_emotions")[i]
        key = f"E{i+9}"
        add(key, f"movie_psc_sd_{fuse_name}", "amplitude fusion", raw("S_M", *emotions),
            ("E0", f"E{i+6}"))
        add(key + "b", f"movie_psc_sd_{fuse_name}_balanced", "amplitude fusion",
            raw("S_M", *emotions), ("E0", f"E{i+6}", key), balanced=True)
    for number, op, family in [(12, "signed", "signed modulation"),
                               (13, "abs", "absolute modulation"),
                               (14, "relative", "relative modulation")]:
        for i, (emotions, label) in enumerate(zip((BROAD, SPECIFIC, ALL_EMOTIONS),
                                                   ("broad", "specific", "all"))):
            terms = tuple((op, a, "M") for a in emotions)
            key = f"E{number}{'abc'[i]}"
            add(key, f"{family.replace(' ', '_')}_{label}", family, terms, ("E0", "B6", f"E{i+6}"))
            add(f"E{number}{'def'[i]}", f"movie_psc_sd_{family.replace(' ', '_')}_{label}",
                family, raw("S_M") + terms, ("E0", "B6", f"E{i+9}", f"E{i+6}", key))
    for op, letter, fused in [("signed", "a", "c"), ("abs", "b", "d")]:
        terms = ((op, "N", "P"),)
        add(f"E15{letter}", f"{op}_valence_contrast", "contrast", terms, ("E0", "B6", "E6", "B0"))
        add(f"E15{fused}", f"movie_psc_sd_{op}_valence_contrast", "contrast", raw("S_M") + terms,
            ("E0", "E6", "E9", f"E15{letter}"))
    for i, (emotions, letter, label) in enumerate(zip((BROAD, SPECIFIC, ALL_EMOTIONS), "abc",
                                                       ("broad", "specific", "all"))):
        terms = tuple(("abs", a, "R") for a in emotions)
        add(f"E16{letter}", f"absolute_rest_change_{label}", "reconfiguration", terms,
            ("B5", "B8", f"E{i+6}", "B0"))
        add(f"E17{letter}", f"d4_absolute_rest_change_{label}", "reconfiguration fusion",
            specs["B5"].terms + terms, ("B5", "B8", f"E{i+6}", f"E16{letter}"))
    terms = tuple(("signed", a, "R") for a in BROAD)
    add("E16s", "signed_rest_change_broad", "reconfiguration", terms, ("B5", "B8", "E6"))
    add("E17s", "d4_signed_rest_change_broad", "reconfiguration fusion",
        specs["B5"].terms + terms, ("B5", "B8", "E6", "E16s"))
    for key, block, name in [
        ("N0", "dem", "demographics"), ("N1", "quality", "motion_quality"),
        ("N2", "site", "site_acquisition"), ("N3", "combined", "combined_nonimaging"),
    ]:
        add(key, name, "non-imaging", refs=("B0",), nuisance=block)
    # Prespecify control counterparts for individual broad-valence amplitudes and all
    # broad-valence forms for which the saved controls have the required inputs.
    counterparts = ("E1", "E2", "E6", "E9", "E9b", "E12a", "E12d", "E13a", "E13d",
                    "E14a", "E14d", "E15a", "E15b", "E15c", "E15d", "E16a", "E17a",
                    "E16s", "E17s")
    for role in FAMILIES:
        for key in counterparts:
            original = specs[key]
            terms = tuple((op, *(f"{a}_{role}" if a in BROAD else a for a in aa))
                          for op, *aa in original.terms)
            add(f"C_{role}_{key}", original.name, "control", terms, original.refs,
                balanced=original.balanced, counterpart=key, control_family=role)
    return specs


def reference(target, spec):
    if spec.family in ("reconfiguration", "reconfiguration fusion"):
        return "B5"
    if spec.family == "baseline" or spec.family == "non-imaging":
        return "B0"
    if spec.family == "control":
        return reference(target, registry()[spec.counterpart])
    return "E0" if target == "externalizing" else "B5"


def primary_reference(target):
    return "E0" if target == "externalizing" else "B5"


def read_fields(path, delimiter, fields, allowed, identities=None):
    rows = {}
    if delimiter == ",":
        with path.open(newline="") as stream:
            source = csv.reader(stream)
            header = next(source)
            index = header.index("participant_id")
            indices = [header.index(field) for field in fields]
            for row in source:
                pid = "sub-" + row[index].strip().removeprefix("sub-")
                if pid in allowed:
                    require(pid not in rows, f"Duplicate metadata ID: {pid}")
                    rows[pid] = [row[i].strip() for i in indices]
    else:
        with path.open("rb") as stream:
            separator = delimiter.encode()
            header = next(stream).decode().rstrip().split(delimiter)
            index = header.index("participant_id")
            indices = [header.index(field) for field in fields]
            # Decode only the identifier first, then only the requested development
            # columns. No shared phenotype outcome columns are parsed.
            for line in stream:
                if index == 0:
                    raw_id = line.partition(separator)[0]
                else:
                    raw_id = line.split(separator, index + 1)[index]
                pid = "sub-" + raw_id.decode().strip().strip('"').removeprefix("sub-")
                if pid in allowed:
                    require(pid not in rows, f"Duplicate metadata ID: {pid}")
                    row = line.split(separator, max(indices) + 1)
                    rows[pid] = [row[i].decode().strip().strip('"') for i in indices]
    if identities is not None:
        # Hash only the selected development columns and records.
        identities[str(path)] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return rows


def split_check(train, held, parent):
    a, b = set(train), set(held)
    require(len(a) == len(train) and len(b) == len(held) and a and b and not a & b and a | b == parent,
            "Frozen split contains overlap, duplicates, omitted participants or an empty partition")


class Data:
    def __init__(self, root):
        self.root = root
        self.production = root / PRODUCTION
        self.identities = {str(PRODUCTION / p): v for p, v in PRODUCTION_HASHES.items()}
        self.identities.update({str(p): v for p, v in SOURCE_HASHES.items()})
        for path, sha in self.identities.items():
            require(digest(root / path) == sha, f"Source hash mismatch: {path}")
        self.doc = read_json(root / ADAPTER)
        for path, key in [(FROZEN, "source_split_sha256"), (ATLAS_PLAN, "source_plan_sha256")]:
            self.identities[str(path)] = self.doc[key]
            require(digest(root / path) == self.doc[key], f"Frozen source identity changed: {path}")
        # The source split contains membership metadata only. Targets come exclusively
        # from the development adapter, never from the shared phenotype table.
        source = read_json(root / FROZEN)
        self.people = {p["id"]: p for p in self.doc["participants"]}
        self.ids = sorted(self.people)
        self.design = {p: i for i, p in enumerate(self.ids)}
        allowed = set(self.ids)
        require(len(allowed) == len(self.doc["participants"]) == 449, "Unique development adapter IDs")
        self.meta = {r["id"]: r for r in source["development"] if r["id"] in allowed}
        require(set(self.meta) == allowed and not allowed & {r["id"] for r in source["reserve"]},
                "Development/reserve membership overlap")
        self.y = {}
        for t in TARGETS:
            require(self.doc["target_columns"][t] == f"{t}_mcelroy_harmonized_all_samples"
                    and set(self.doc["eligible"][t]) == allowed, "Target definition or availability")
            self.y[t] = np.array([self.people[p][t] for p in self.ids], dtype=float)
            require(np.isfinite(self.y[t]).all(), f"Frozen target unavailable: {t}")
        require(len(self.doc["outer"]) == len(source["folds"]) == 5, "Frozen outer fold count")
        self.frozen = self.doc["outer"]
        self.outer_assignment = {}
        self.inner_assignment = {p: {} for p in self.ids}
        for i, (fold, original) in enumerate(zip(self.frozen, source["folds"]), 1):
            require(len(fold["inner"]) == len(original["inner"]) == 4, "Frozen inner fold count")
            split_check(fold["train"], fold["val"], allowed)
            for split, orig in [(fold, original), *zip(fold["inner"], original["inner"])]:
                require(split["train"] == sorted(set(orig["train"]) & allowed)
                        and split["val"] == sorted(set(orig["valid"]) & allowed), "Changed frozen splits")
            for p in fold["val"]:
                require(p not in self.outer_assignment, "Duplicated outer test participant")
                self.outer_assignment[p] = i
            for j, inner in enumerate(fold["inner"], 1):
                split_check(inner["train"], inner["val"], set(fold["train"]))
                for p in inner["val"]:
                    require(str(i) not in self.inner_assignment[p], "Duplicate inner held-out participant")
                    self.inner_assignment[p][str(i)] = j
            require(all(str(i) in self.inner_assignment[p] for p in fold["train"]), "Incomplete inner coverage")
        require(set(self.outer_assignment) == allowed, "Incomplete outer coverage")

        config = read_json(self.production / "config.json")
        completion = read_json(self.production / "completion.json")
        self.labels = config["atlas_labels"]
        require(self.labels == read_json(root / ATLAS_PLAN)["atlas_labels"] and len(set(self.labels)) == 63,
                "Frozen parcel ordering")
        require(config["rest_matched_control"] == "DEFERRED_EXTRA_4D_IO"
                and completion["execution_status"] == "COMPLETE"
                and completion["report_sha256"] == PRODUCTION_HASHES["report.md"], "Production receipt")
        self.control_definitions = config["controls"]
        self.annotation = next((Path(p), h) for p, h in config["protected"].items()
                               if p.endswith("ThePresent_summary_codes_10Hz_intuitivenames.csv"))
        self.identities[str(self.annotation[0])] = self.annotation[1]
        require(digest(self.annotation[0]) == self.annotation[1], "Production annotation changed")
        accounting = pd.read_csv(self.production / "participant_accounting.tsv", sep="\t").set_index("participant_id")
        require(accounting.index.is_unique and set(accounting.index) == allowed
                and accounting.status.eq("COMPLETE").all(), "Production participant accounting")
        self.rgb = set(accounting.index[accounting.rgb_common])
        require(len(self.rgb) == 427, "Historical restricted roster size")
        ledger = json.loads(archived_section(root / RGB, "Membership and exclusion ledger", "json"))
        require(self.rgb == {p for p, row in ledger.items() if row["included"]}, "Archived RGB roster mismatch")
        for p in self.ids:
            require(accounting.at[p, "site"] == self.meta[p]["site"]
                    and accounting.at[p, "outer_fold"] == self.outer_assignment[p], "Production roster fold/site")
        self.manifest = pd.read_csv(self.production / "representation_manifest.tsv", sep="\t",
                                    dtype={"producing_job": "Int64"}, float_precision="round_trip")
        man = self.manifest
        require(not man.duplicated(["participant_id", "representation"]).any()
                and set(man.participant_id) == allowed and len(man) == 449 * 5
                and set(man.representation) == {BLOCKS[a] for a in ALL_EMOTIONS}
                and man.development.all() and man.version.eq("w2_rms_v01").all(), "Representation manifest identity")
        require(man.status.value_counts().to_dict() == {"COMPLETE": 2157, "UNSUPPORTED": 88}, "Production decisions")
        for row in man.itertuples():
            require(row.site == self.meta[row.participant_id]["site"]
                    and row.outer_fold == self.outer_assignment[row.participant_id]
                    and json.loads(row.inner_validation_folds) == self.inner_assignment[row.participant_id]
                    and row.rgb_common == (row.participant_id in self.rgb)
                    and row.weight_sha256 == config["weights"][row.representation]
                    and row.annotation_sha256 == self.annotation[1]
                    and row.phase1_eligible == row.production_eligible == row.anatomy_available == (row.status == "COMPLETE"),
                    "Representation eligibility or fold mismatch")
        maps = man[man.status.eq("COMPLETE")]
        require(maps.qc.eq("PASS").all() and maps.sha256.str.fullmatch(r"[0-9a-f]{64}").all()
                and maps.producing_job.eq(8855623).all(), "Completed map receipt")
        self.available = {a: set(maps.loc[maps.representation.eq(BLOCKS[a]), "participant_id"])
                          for a in ALL_EMOTIONS}
        require({a: len(p) for a, p in self.available.items()} == EXPECTED, "Emotion availability")
        self.common = set.intersection(*(self.available[a] for a in ALL_EMOTIONS))
        require(len(self.common) == 390 and len(self.intersection(BROAD)) == 425
                and len(self.intersection(SPECIFIC)) == 395, "Joint availability")
        self.available.update({a: allowed for a in ("S_R", "S_M", "M", "R")})
        self.map_files = [Path(r.path) for r in maps.itertuples()]
        for row in maps.itertuples():
            expected = root / "processed/emotion_aware/w2_rms_v01" / row.participant_id / f"{row.representation}_rms.nii.gz"
            require(Path(row.path) == expected and Path(row.shared_mask) == Path(self.people[row.participant_id]["mask"]),
                    "Development map or mask path")
        self.x, self.feature_qc, self.control_support = self.load_features(maps)
        self.nuisance, self.nuisance_columns = self.load_nuisance()
        print("Verified production availability", {k: len(v) for k, v in self.available.items()},
              "common", len(self.common), "historical", len(self.rgb), flush=True)

    def intersection(self, blocks):
        return set(self.ids).intersection(*(self.available[b] for b in blocks))

    def load_features(self, maps):
        matrices, qc = {}, []
        primary = pd.read_csv(self.production / "anatomical_features.tsv", sep="\t",
                              float_precision="round_trip")
        controls = pd.read_csv(self.production / "control_features.tsv", sep="\t",
                               float_precision="round_trip")
        anatomy_columns = ["participant_id", "representation", "parcel_index", "parcel", "voxel_count", *STATS]
        require(list(primary.columns) == anatomy_columns + ["map_sha256"] and len(primary) == 249039,
                "Anatomical feature schema")
        support_columns = ["eligible", "definition", "sha256", "ess", "nominal_ess",
                           "retained_fraction", "retained_positive_frames"]
        require(list(controls.columns) == anatomy_columns + support_columns and len(controls) == 164430,
                "Control feature schema")
        reverse = {v: k for k, v in BLOCKS.items()}
        control_names = {f"{BLOCKS[a]}_{role}": f"{a}_{role}" for a in BROAD for role in FAMILIES}
        support = controls[["participant_id", "representation", *support_columns]].drop_duplicates()
        require(not support.duplicated(["participant_id", "representation"]).any()
                and set(support.representation) == set(control_names), "Unique control support metadata")
        support["block"] = support.representation.map(control_names)
        for name, group in support.groupby("block"):
            a, role = name.split("_")
            require(set(group.participant_id) == self.available[a]
                    and group.definition.eq(self.control_definitions[role]).all()
                    and group.sha256.str.fullmatch(r"[0-9a-f]{64}").all()
                    and np.isfinite(group[["ess", "nominal_ess", "retained_fraction"]].to_numpy()).all(),
                    "Control support definitions or coverage")
            self.available[name] = set(group.loc[group.eligible, "participant_id"])
        expected_hashes = maps.set_index(["participant_id", "representation"]).sha256.sort_index()
        supplied = primary.loc[primary.map_sha256.notna(), ["participant_id", "representation", "map_sha256"]]
        supplied = supplied.drop_duplicates().set_index(["participant_id", "representation"]).map_sha256.sort_index()
        require(expected_hashes.equals(supplied)
                and primary.map_sha256.notna().equals(primary.representation.isin([BLOCKS[a] for a in ALL_EMOTIONS])),
                "Anatomical map hashes differ from production manifest")
        counts = {}
        for frame, names in [(primary, reverse), (controls[controls.eligible], control_names)]:
            require(set(frame.participant_id) <= set(self.ids)
                    and not frame.duplicated(["participant_id", "representation", "parcel_index"]).any()
                    and frame.parcel_index.map(dict(enumerate(self.labels, 1))).equals(frame.parcel),
                    "Unexpected participant, duplicate parcel or invalid atlas label")
            expected_names = {k for k, block in names.items() if self.available[block]}
            require(set(frame.representation) == expected_names, "Unexpected anatomical representation")
            for name, group in frame.groupby("representation"):
                block = names[name]
                found = sorted(self.available[block])
                require(set(group.participant_id) == set(found) and len(group) == 63 * len(found),
                        f"Incomplete anatomy for {block}")
                group = group.sort_values(["participant_id", "parcel_index"])
                values = group[STATS].to_numpy()
                coverage = group.voxel_count.to_numpy()
                require(np.isfinite(coverage).all() and (coverage >= 0).all()
                        and np.all(coverage == np.floor(coverage))
                        and np.array_equal(np.isnan(values), np.broadcast_to(coverage[:, None] == 0, values.shape))
                        and not np.isinf(values).any() and np.all(values[np.isfinite(values)] >= 0),
                        f"Invalid coverage or feature values: {block}")
                matrices[block] = np.full((len(self.ids), 126), np.nan)
                matrices[block][[self.design[p] for p in found]] = values.reshape(-1, 126)
                counts[block] = dict(zip(found, coverage.reshape(-1, 63)))
                qc.append(dict(block=block, participants=len(found), width=126,
                               missing_cells=int(np.isnan(values).sum()), nonfinite_nonmissing=0))
        for block, records in counts.items():
            require(all(np.array_equal(c, counts["S_M"][p]) for p, c in records.items()),
                    f"Shared-mask parcel coverage differs: {block}")
        numerical = pd.read_csv(self.production / "numerical_qc.tsv", sep="\t").set_index("participant_id")
        require(numerical.index.is_unique and set(numerical.index) == set(self.ids)
                and numerical.status.eq("PASS").all() and numerical.movie_rms_from_residuals.all()
                and numerical.rest_rms_from_archive.all(), "Production numerical QC")
        for state, a, b in [("rest", "R", "S_R"), ("movie", "M", "S_M")]:
            factor = numerical.loc[self.ids, f"{state}_conversion_factor"].to_numpy()
            require(np.allclose(matrices[a], matrices[b] * factor[:, None],
                                rtol=3e-7, atol=2e-7, equal_nan=True),
                    f"{state} whole-run RMS is inconsistent with the audited conversion")
        return matrices, qc, support

    def load_nuisance(self):
        motion_fields = [f"{state}_{name}" for state in ("rest", "movie") for name in ("mean_fd", "usable_frames")]
        allowed = set(self.ids)
        self.selected_fields = {}
        ph = read_fields(self.root / PHENOTYPE, "\t", ["age", "sex"], allowed, self.selected_fields)
        motion = read_fields(self.root / MOTION, ",", motion_fields, allowed, self.selected_fields)
        def numeric(value):
            try:
                return float(value)
            except (TypeError, ValueError):
                return np.nan
        # Archived treatment contrasts use Female as the reference. Frozen acquisition
        # metadata supplies the site and acquisition taxonomy, independent of outcomes.
        require({r[1] for r in ph.values()} <= {"Female", "Male", "", "NA", "NaN", "n/a"},
                "Unexpected recorded sex level")
        sites = sorted({r["site"] for r in self.meta.values()})
        acquisitions = sorted({r["acquisition"] for r in self.meta.values()})
        acq_varies = any(len({r["acquisition"] for r in self.meta.values() if r["site"] == s}) > 1 for s in sites)
        site_columns = [f"site={s}" for s in sites[1:]]
        if acq_varies:
            site_columns += [f"acquisition={a}" for a in acquisitions[1:]]
        quality_columns = motion_fields + ["mask_voxels", "mask_retained_fraction"]
        dem, site, quality = [], [], []
        self.processing_records = []
        for p in self.ids:
            age, sex = ph.get(p, ("", ""))
            age = numeric(age)
            male = float(sex == "Male") if sex in ("Female", "Male") else np.nan
            dem.append([age, male, age * male])
            rec = self.meta[p]
            row = [float(rec["site"] == s) for s in sites[1:]]
            if acq_varies:
                row.extend(float(rec["acquisition"] == a) for a in acquisitions[1:])
            site.append(row)
            path = Path(self.people[p]["mask"]).with_name("processing_record.json")
            self.processing_records.append(path)
            signal = read_json(path)["signal_quality"]
            quality.append([*[numeric(v) for v in motion.get(p, [""] * len(motion_fields))],
                            signal["retained_voxels"], signal["retained_fraction"]])
        dem, site, quality = map(lambda v: np.asarray(v, dtype=float), (dem, site, quality))
        return (dict(dem=dem, site=site, quality=quality, combined=np.c_[dem, site, quality]),
                dict(dem=["age", "sex=Male", "age*sex=Male"], site=site_columns, quality=quality_columns,
                     combined=["age", "sex=Male", "age*sex=Male", *site_columns, *quality_columns]))

    def splits(self, participants):
        participants = set(participants)
        require(participants <= set(self.ids), "Participant outside frozen development")
        def restricted(split, parent):
            tr, va = [[p for p in split[k] if p in participants] for k in ("train", "val")]
            split_check(tr, va, parent)
            return np.asarray([self.design[p] for p in tr]), np.asarray([self.design[p] for p in va])
        for fold in self.frozen:
            outer = restricted(fold, participants)
            parent = set(np.asarray(self.ids)[outer[0]])
            yield outer, [restricted(s, parent) for s in fold["inner"]]


def metrics(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    err = pred - y
    mse = np.mean(err**2)
    varied = np.ptp(y) > 0 and np.ptp(pred) > 0
    slope = np.cov(y, pred, ddof=0)[0, 1] / pred.var() if varied else np.nan
    return dict(n=len(y), mse=mse, rmse=np.sqrt(mse), mae=np.abs(err).mean(),
                r2=1-mse/y.var() if y.var() else np.nan,
                pearson=np.corrcoef(y, pred)[0, 1] if varied else np.nan,
                spearman=spearmanr(y, pred).statistic if varied else np.nan,
                bias=err.mean(), predicted_mean=pred.mean(), predicted_sd=pred.std(),
                observed_mean=y.mean(), observed_sd=y.std(), sd_ratio=pred.std()/y.std() if y.std() else np.nan,
                calibration_slope=slope, calibration_intercept=y.mean() - slope * pred.mean())


def aligned_difference(a, b, absolute=False):
    require(a.shape == b.shape and a.ndim == 2, "Incompatible anatomical feature blocks")
    value = a - b
    return np.abs(value) if absolute else value


def relative_floor(training):
    result = np.full(training.shape[1], DENOMINATOR_MIN)
    for i, col in enumerate(training.T):
        positives = col[np.isfinite(col) & (col > DENOMINATOR_MIN)]
        if len(positives):
            result[i] = max(DENOMINATOR_MIN, np.percentile(positives, DENOMINATOR_PERCENTILE))
    return result


def relative_values(a, b, floor):
    numerator = aligned_difference(a, b)
    valid = np.isfinite(b) & (b > DENOMINATOR_MIN)
    values = np.divide(numerator, np.maximum(b, floor), where=valid, out=np.full_like(numerator, np.nan))
    return values


def feature_matrices(data, spec, train, held):
    left, right = [], []
    floor = relative_floor(data.x["M"][train]) if any(t[0] == "relative" for t in spec.terms) else None
    for op, a, *other in spec.terms:
        first = data.x[a]
        if op == "relative":
            b = data.x[other[0]]
            left.append(relative_values(first[train], b[train], floor))
            right.append(relative_values(first[held], b[held], floor))
        else:
            features = first if op == "raw" else aligned_difference(first, data.x[other[0]], op == "abs")
            left.append(features[train])
            right.append(features[held])
    diag = []
    if floor is not None:
        for split, indices in [("train", train), ("held", held)]:
            b = data.x["M"][indices]
            for i, f in enumerate(floor):
                valid = np.isfinite(b[:, i]) & (b[:, i] > DENOMINATOR_MIN)
                diag.append(dict(partition=split, parcel_index=i//2+1, statistic=STATS[i%2], floor=f,
                                 total=len(indices), clipped=int(np.sum(valid & (b[:, i] < f))),
                                 invalid=int(np.sum(~valid))))
    return np.column_stack(left), np.column_stack(right), diag


def standardize(train, held):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    train_fill = imputer.fit_transform(train)
    return scaler.fit_transform(train_fill), scaler.transform(imputer.transform(held))


def project(a, b, maximum):
    # Archived solver, fit_transform convention and numerical-rank cutoff.
    count = min(maximum, min(a.shape) - 1)
    if count < 1:
        return a[:, :0], b[:, :0], 0
    pca = PCA(n_components=count, svd_solver="full", whiten=False)
    # A fully constant training design has rank zero and cannot enter the grid.
    if not np.any(a != a[0]):
        return a[:, :0], b[:, :0], 0
    x, z = pca.fit_transform(a), pca.transform(b)
    sv = pca.singular_values_
    rank = int(np.count_nonzero(sv > sv.max() * max(a.shape) * np.finfo(float).eps))
    return x, z, rank


def transform(data, spec, train, held, maximum):
    ctrl_train = ctrl_held = np.empty((0, 0))
    if spec.nuisance:
        x = data.nuisance[spec.nuisance]
        ctrl_train, ctrl_held = standardize(x[train], x[held])
    if not spec.terms:
        return ctrl_train, ctrl_held, None, [], ctrl_train.shape[1], 0
    a, b, diag = feature_matrices(data, spec, train, held)
    missing = int(np.isnan(a).sum())
    a, b = standardize(a, b)
    if spec.balanced:
        widths = (126, a.shape[1] - 126)
        weights = np.repeat([w**-0.5 for w in widths], widths)
        a *= weights
        b *= weights
    if spec.residual:
        nuisance = Ridge(alpha=1).fit(ctrl_train, a)
        a, b = a - nuisance.predict(ctrl_train), b - nuisance.predict(ctrl_held)
    a, b, rank = project(a, b, maximum)
    if spec.residual:
        ctrl_train, ctrl_held = ctrl_train[:, :0], ctrl_held[:, :0]
    return a, b, rank, diag, ctrl_train.shape[1], missing


def evaluated_fold(data, spec, y, train, held, options, need_train=False):
    a, b, rank, diag, controls, missing = transform(data, spec, train, held,
                                                  max((n or 0) for n, _ in options))
    if spec.nuisance and spec.terms and not spec.residual:
        x = data.nuisance[spec.nuisance]
        c, d = standardize(x[train], x[held])
    output = {}
    for n, alpha in options:
        if n is not None and n > rank:
            continue
        if n is None:
            x, z = a, b
        elif controls:
            x, z = np.c_[a[:, :n], c], np.c_[b[:, :n], d]
        else:
            x, z = a[:, :n], b[:, :n]
        model = Ridge(alpha=alpha).fit(x, y[train])
        pred = model.predict(z).ravel()
        require(np.isfinite(pred).all(), "Nonfinite held-out prediction")
        output[n, alpha] = (pred, float(np.sum((pred - y[held]) ** 2)),
                            model.predict(x).ravel() if need_train else None)
    return output, rank, diag, controls, missing


def fit(data, spec, target, participants, verbose=True):
    y = data.y[target]
    choices = [(n, a) for n in (PCA_COMPONENTS if spec.terms else (None,))
               for a in (NUISANCE_ALPHAS if spec.nuisance else RIDGE_ALPHAS)]
    prediction, folds_out, all_inner, selected, floors, compositions = [], [], [], [], [], []
    for outer, ((train, held), inner) in enumerate(data.splits(participants), 1):
        if not spec.terms and not spec.nuisance:
            pred, fit_pred = [np.full(len(ix), y[train].mean()) for ix in (held, train)]
            chosen, loss, eligible, rank, controls, missing = (None, None), np.nan, 0, None, 0, 0
        else:
            all_scores = []
            for j, (tr, va) in enumerate(inner, 1):
                scores, inner_rank, diag, _, _ = evaluated_fold(data, spec, y, tr, va, choices)
                all_scores.append(scores)
                floors.extend(dict(outer_fold=outer, inner_fold=j, **r) for r in diag)
                all_inner.extend(dict(outer_fold=outer, inner_fold=j, candidate_order=k,
                                      components=n, alpha=a, validation_n=len(va), training_rank=inner_rank,
                                      sse=scores[n, a][1] if (n, a) in scores else np.nan,
                                      mse=scores[n, a][1]/len(va) if (n, a) in scores else np.nan,
                                      status="eligible" if (n, a) in scores else "invalid training rank")
                                 for k, (n, a) in enumerate(choices, 1))
                if verbose:
                    print(f"Outer {outer}, inner {j}: {len(scores)}/{len(choices)} candidates eligible", flush=True)
            pooled = [(opt, sum(s[opt][1] for s in all_scores))
                      for opt in choices if all(opt in s for s in all_scores)]
            require(pooled, f"{spec.id} outer fold {outer}: no eligible PCA–ridge candidates")
            chosen, loss = min(pooled, key=lambda z: z[1])
            eligible = len(pooled)
            fitted, rank, diag, controls, missing = evaluated_fold(data, spec, y, train, held, [chosen], True)
            floors.extend(dict(outer_fold=outer, inner_fold=0, **r) for r in diag)
            require(chosen in fitted, f"{spec.id} selected PCA is invalid on refit")
            pred, _, fit_pred = fitted[chosen]
        n, alpha = chosen
        row = dict(outer_fold=outer, components=n, alpha=alpha,
                   inner_pooled_mse=loss/sum(len(va) for _, va in inner),
                   eligible_candidates=eligible, training_rank_through_requested_components=rank,
                   imaging_width=spec.width, nuisance_width=controls, effective_width=(n or 0)+controls,
                   training_missing_imaging_values=missing)
        selected.append(row)
        fold_metrics = {f"{prefix}_{k}": v for prefix, vals in
                        [("train", metrics(y[train], fit_pred)), ("held", metrics(y[held], pred))]
                        for k, v in vals.items()}
        folds_out.append({**row, **fold_metrics})
        for j, (tr, va) in [(0, (train, held)), *enumerate(inner, 1)]:
            for name, indices in [("train", tr), ("held", va)]:
                site_counts = Counter(data.meta[data.ids[i]]["site"] for i in indices)
                compositions.extend(dict(outer_fold=outer, inner_fold=j, partition=name, site=s,
                                         site_n=c, partition_n=len(indices)) for s, c in sorted(site_counts.items()))
        prediction.extend(dict(participant_id=data.ids[i], target=target, input_type=spec.input_type,
                               outer_fold=outer, observed=y[i], predicted=p, components=n, alpha=alpha)
                          for i, p in zip(held, pred))
        if verbose:
            print(f"Outer {outer}: {chosen}; train MSE {fold_metrics['train_mse']:.8f}, "
                  f"held MSE {fold_metrics['held_mse']:.8f}", flush=True)
    pred = pd.DataFrame(prediction).sort_values("participant_id").reset_index(drop=True)
    require(pred.participant_id.is_unique and set(pred.participant_id) == set(participants), "Incomplete OOF coverage")
    return pred, folds_out, all_inner, selected, floors, compositions


def synthetic_checks():
    a, b = np.array([[4., 1., np.nan]]), np.array([[2., 3., 1.]])
    require(np.array_equal(aligned_difference(a, b), [[2., -2., np.nan]], equal_nan=True),
            "Synthetic signed difference")
    require(np.array_equal(aligned_difference(a, b, True), [[2., 2., np.nan]], equal_nan=True),
            "Synthetic absolute difference")
    movie = np.array([[0., 1e-9, np.nan, 2., 4.], [0., 1e-9, 0., 4., 6.]])
    floor = relative_floor(movie)
    v = relative_values(np.full((1, 5), 5.), np.array([[0., 1e-9, np.nan, 1., 8.]]), floor)
    require(np.isnan(v[0, :3]).all() and v[0, 3] == 4/floor[3] and v[0, 4] == -3/8,
            "Synthetic missing and floored denominators")
    train, held = standardize(np.array([[0., np.nan], [2., 4.], [np.nan, 4.]]),
                              np.array([[999., np.nan], [np.nan, 4.]]))
    require(np.allclose(train.mean(0), 0) and held[0, 0] > 100 and np.array_equal(held[1], [0., 0.]),
            "Synthetic training-only imputation and scaling")
    x = np.arange(24.).reshape(8, 3)
    require(project(x, x, 64)[2] == 1 and project(x[:1], x, 64)[2] == 0,
            "Synthetic PCA rank limit")
    for callback in [lambda: split_check(["a", "a"], ["b"], {"a", "b"}),
                     lambda: split_check(["a"], ["a"], {"a", "b"}),
                     lambda: split_check(["a"], ["b"], {"a", "reserve"}),
                     lambda: aligned_difference(a, b[:, :1])]:
        try:
            callback()
        except ValueError:
            continue
        raise ValueError("Synthetic invalid alignment/split/duplicate was accepted")
    observed, predicted = np.array([1., 2., 3.]), np.array([1., 2., 4.])
    require(np.isclose(metrics(observed, predicted)["r2"], .5), "Synthetic residual R²")
    print("Synthetic engineering checks PASS", flush=True)


def verify_history(data, specs, directory):
    columns = ["configuration", "participant", "fold", "observed", "predicted"]
    history = pd.read_csv(io.StringIO(archived_section(data.root / ANATOMY,
                          "Participant-level OOF predictions", "tsv")), sep="\t", float_precision="round_trip")
    require(list(history.columns) == columns, "Archived prediction columns")
    designs = {"E0": "A0", "B5": "D4_absolute", "N0": "E3_age_sex", "N3": "E5_combined"}
    raw_choices = archived_section(data.root / TEMPORAL, "Fold fits, choices and failures", "json")
    saved_choices = json.loads(raw_choices)
    maps = {"E0": "R2", "B5": "R6", "N0": "F1", "N3": "R7"}
    attempts = []
    for participants in (set(data.ids), data.rgb):
        for target in TARGETS:
            for key, archive in designs.items():
                tag = f"{len(participants)}/{target}/{archive}"
                archived = history[history.configuration.eq(tag)].sort_values("participant")
                pred, _, _, selected, _, _ = fit(data, specs[key], target, participants, False)
                require(archived.participant.tolist() == pred.participant_id.tolist()
                        and np.array_equal(archived.observed, pred.observed)
                        and np.array_equal(archived.fold, pred.outer_fold), f"Historical identities {tag}")
                error = np.abs(archived.predicted.to_numpy() - pred.predicted.to_numpy())
                archived_selected = saved_choices[f"{len(participants)}/{target}/{maps[key]}"]["folds"]
                current_choice = [(r["components"], r["alpha"]) for r in selected]
                archived_choice = [(r["selected"][3], r["selected"][4]) for r in archived_selected]
                passed = error.max() <= TOL and current_choice == archived_choice
                attempts.append(dict(configuration=tag, archive_path=str(ANATOMY), n=len(pred),
                                     r2=metrics(pred.observed, pred.predicted)["r2"], max_absolute_error=error.max(),
                                     mean_absolute_error=error.mean(), selected_match=current_choice == archived_choice,
                                     selected=json.dumps(current_choice), tolerance=TOL, status="PASS" if passed else "FAIL"))
                print("Reproduction", attempts[-1], flush=True)
    table(directory / "reproduction_verification.tsv", attempts)
    require(all(r["status"] == "PASS" for r in attempts), "Historical prediction reproduction failed")
    first = fit(data, specs["E0"], "externalizing", data.rgb, False)[0]
    second = fit(data, specs["E0"], "externalizing", data.rgb, False)[0]
    require(first.equals(second), "Repeated historical prediction stability")
    return attempts


def spectrum_verified(pred, choices, inner, spec):
    for row in choices.itertuples():
        fold = pred[pred.outer_fold.eq(row.outer_fold)]
        if spec.terms:
            require(fold.components.eq(row.components).all(), "Saved PCA selection differs from predictions")
        if spec.terms or spec.nuisance:
            cols = inner[inner.outer_fold.eq(row.outer_fold)].copy()
            cols = cols[cols.status.eq("eligible")]
            options = cols.groupby("candidate_order").agg(
                split_count=("inner_fold", "nunique"), sse=("sse", "sum"),
                components=("components", "first"), alpha=("alpha", "first"),
                n=("validation_n", "sum")).reset_index()
            options = options[options.split_count.eq(4)].sort_values(["sse", "candidate_order"])
            first = options.iloc[0]
            require((not spec.terms or first.components == row.components)
                    and first.alpha == row.alpha and fold.alpha.eq(row.alpha).all()
                    and abs(first.sse/first.n - row.inner_pooled_mse) <= TOL,
                    "Saved hyperparameters do not minimize pooled inner-validation error")


def roster_key(participants):
    return hashlib.sha256("\n".join(sorted(participants)).encode()).hexdigest()


def write_result(path, data, spec, target, cohort, participants, job, identities):
    path.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with (path / "log.txt").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            config = dict(**job, target=target, input_type=spec.input_type, cohort=cohort,
                          participant_sha256=roster_key(participants), n=len(participants), imaging_width=spec.width,
                          nuisance_columns=data.nuisance_columns.get(spec.nuisance, []),
                          source_sha256=identities, target_column=data.doc["target_columns"][target],
                          dim_grid=PCA_COMPONENTS if spec.terms else (),
                          alpha_grid=NUISANCE_ALPHAS if spec.nuisance else RIDGE_ALPHAS)
            write_json(path / "config.json", config)
            write_json(path / "feature_definition.json", dict(**asdict(spec), formula=spec.definition,
                       parcel_order=data.labels, stat_order=STATS, block_weights=[126**-.5, (spec.width-126)**-.5]
                       if spec.balanced else [], denominator_percentile=DENOMINATOR_PERCENTILE,
                       denominator_missing_at_or_below=DENOMINATOR_MIN))
            print(json.dumps(config, indent=2), flush=True)
            print("Source block diagnostics", [r for r in data.feature_qc if r["block"] in spec.blocks], flush=True)
            pred, folds, inner, selected, floors, composition = fit(data, spec, target, participants)
            pred["cohort"] = cohort
            pred.to_csv(path / "predictions.tsv", sep="\t", index=False)
            table(path / "fold_metrics.tsv", folds)
            table(path / "selected_hyperparameters.tsv", selected)
            table(path / "inner_validation_metrics.tsv", inner, ["outer_fold", "inner_fold", "candidate_order",
                  "components", "alpha", "validation_n", "training_rank", "sse", "mse", "status"])
            table(path / "fold_site_composition.tsv", composition)
            if floors:
                table(path / "relative_denominator_floors.tsv", floors)
            table(path / "participant_manifest.tsv", [dict(
                participant_id=p, cohort=cohort, target=target, site=data.meta[p]["site"],
                acquisition=data.meta[p]["acquisition"], outer_fold=data.outer_assignment[p],
                inner_validation_folds=json.dumps(data.inner_assignment[p], sort_keys=True))
                for p in sorted(participants)])
            write_json(path / "metrics.json", metrics(pred.observed, pred.predicted))
            print("Pooled metrics", clean(metrics(pred.observed, pred.predicted)), flush=True)
            write_json(path / "completion.json", dict(status="PASS", runtime_seconds=time.monotonic()-start,
                       prediction_sha256=digest(path / "predictions.tsv")))
            print("PASS", "seconds", time.monotonic()-start, flush=True)
        except Exception as error:
            traceback.print_exc()
            write_json(path / "completion.json", dict(status="FAIL", error=str(error),
                       runtime_seconds=time.monotonic()-start))
            raise


def verify_result(path, data, spec, target, cohort, participants):
    done = read_json(path / "completion.json")
    cfg = read_json(path / "config.json")
    require(done["status"] == "PASS" and digest(path / "predictions.tsv") == done["prediction_sha256"]
            and cfg["participant_sha256"] == roster_key(participants)
            and cfg["source_sha256"] == data.identities and cfg["target"] == target
            and cfg["cohort"] == cohort and cfg["input_type"] == spec.input_type,
            f"Invalid previously written result: {path}")
    stored = read_json(path / "feature_definition.json")
    require(all(stored[k] == v for k, v in clean(asdict(spec)).items()) and stored["parcel_order"] == data.labels
            and stored["stat_order"] == STATS, "Feature specification differs from registry")
    p = pd.read_csv(path / "predictions.tsv", sep="\t", float_precision="round_trip").sort_values("participant_id")
    pm = pd.read_csv(path / "participant_manifest.tsv", sep="\t").sort_values("participant_id")
    require(p.participant_id.tolist() == pm.participant_id.tolist() == sorted(participants)
            and p.outer_fold.tolist() == [data.outer_assignment[q] for q in p.participant_id]
            and p.outer_fold.equals(pm.outer_fold)
            and p.target.eq(target).all() and p.cohort.eq(cohort).all() and p.input_type.eq(spec.input_type).all()
            and p.participant_id.is_unique and np.isfinite(p.predicted).all()
            and np.array_equal(p.observed, data.y[target][[data.design[q] for q in p.participant_id]]),
            "Saved prediction or membership verification")
    for row in pm.itertuples():
        require(json.loads(row.inner_validation_folds) == data.inner_assignment[row.participant_id]
                and row.site == data.meta[row.participant_id]["site"], "Saved nested fold or site assignments")
    choices = pd.read_csv(path / "selected_hyperparameters.tsv", sep="\t", float_precision="round_trip")
    inner = pd.read_csv(path / "inner_validation_metrics.tsv", sep="\t", float_precision="round_trip")
    require(choices.outer_fold.tolist() == [1, 2, 3, 4, 5], "Missing outer refit selections")
    spectrum_verified(p, choices, inner, spec)
    recalculated = clean(metrics(p.observed, p.predicted))
    saved = read_json(path / "metrics.json")
    require(all((saved[k] is v if v is None else abs(saved[k] - v) <= TOL)
                for k, v in recalculated.items()), "Saved pooled metrics mismatch")
    folds = pd.read_csv(path / "fold_metrics.tsv", sep="\t").set_index("outer_fold")
    for k, sub in p.groupby("outer_fold"):
        calculated = metrics(sub.observed, sub.predicted)
        require(all(abs(calculated[m] - folds.at[k, "held_" + m]) <= TOL for m in ("mse", "mae", "r2")),
                "Saved outer held metrics mismatch")
    return p.reset_index(drop=True)


def paired(candidate, reference_predictions, site_lookup):
    for col in ("participant_id", "target", "outer_fold", "observed"):
        require(candidate[col].equals(reference_predictions[col]), f"Unmatched paired {col}")
    y = candidate.observed.to_numpy()
    p, q = candidate.predicted.to_numpy(), reference_predictions.predicted.to_numpy()
    e = (p-y)**2 - (q-y)**2
    require(np.isclose(e.mean(), metrics(y, p)["mse"] - metrics(y, q)["mse"], atol=TOL),
            "Incorrect paired direction or error metric")
    require(np.isclose(-e.mean()/y.var(), metrics(y, p)["r2"] - metrics(y, q)["r2"], atol=TOL),
            "Incorrect paired R² direction")
    rng = np.random.default_rng(SEED)
    draws = np.zeros(BOOTSTRAPS)
    total_y, total_y2 = np.zeros(BOOTSTRAPS), np.zeros(BOOTSTRAPS)
    fold_rows, site_rows = [], []
    for k in range(1, 6):
        ii = np.flatnonzero(candidate.outer_fold.to_numpy() == k)
        sampled = rng.choice(ii, (BOOTSTRAPS, len(ii)), replace=True)
        draws += e[sampled].sum(1)
        total_y += y[sampled].sum(1)
        total_y2 += (y[sampled]**2).sum(1)
        fold_rows.append(dict(outer_fold=k, n=len(ii), delta_mse=e[ii].mean(),
                              candidate_mse=np.mean((p[ii]-y[ii])**2), reference_mse=np.mean((q[ii]-y[ii])**2)))
    sites = candidate.participant_id.map(site_lookup)
    for s in sorted(sites.unique()):
        ix = np.asarray(sites.eq(s))
        site_rows.append(dict(site=s, n=int(ix.sum()), delta_mse=e[ix].mean(),
                              candidate_r2=metrics(y[ix], p[ix])["r2"], reference_r2=metrics(y[ix], q[ix])["r2"]))
    draws /= len(e)
    low, high = np.quantile(draws, (.025, .975))
    rlow, rhigh = np.quantile(-draws / (total_y2/len(e) - (total_y/len(e))**2), (.025, .975))
    leave_one = (e.sum() - e) / (len(e)-1)
    return dict(n=len(e), delta_mse=e.mean(), delta_r2=-e.mean()/y.var(), ci_low=low, ci_high=high,
                delta_r2_ci_low=rlow, delta_r2_ci_high=rhigh, median_squared_error_difference=np.median(e),
                loo_delta_mse_min=leave_one.min(), loo_delta_mse_max=leave_one.max(),
                largest_influence_participant=candidate.participant_id.iloc[np.argmax(np.abs(leave_one-e.mean()))],
                folds_improved=sum(r["delta_mse"] < 0 for r in fold_rows)), fold_rows, site_rows


class Study:
    def __init__(self, data, args, directory, job, specs):
        self.data, self.args, self.directory, self.job, self.specs = data, args, directory, job, specs
        self.results = directory.parents[2]
        self.identity = data.identities
        self.entries, self.predictions = {}, {}
        self.comparisons, self.foldwise, self.sitewise = [], [], []
        self.failures, self.selection = [], []
        self.current = job["experiment"]
        self.source_jobs = set(args.source_job)
        self.started = time.monotonic()
        self.max_experiment = (args.max_experiment if args.mode in ("full", "aggregate") else self.current)
        self.control_meta = []
        self.emotions = [s for s in specs.values() if s.id.startswith("E") and s.id != "E0"]
        self.frozen_registry()

    def frozen_registry(self):
        rows = []
        for spec in self.specs.values():
            controls = [s.id for s in self.specs.values() if s.counterpart == spec.id]
            rows.append(dict(**asdict(spec), input_type=spec.input_type, formula=spec.definition,
                             expected_imaging_width=spec.width, targets=",".join(TARGETS), primary_cohort=COHORT,
                             externalizing_primary_reference=reference("externalizing", spec),
                             internalizing_primary_reference=reference("internalizing", spec),
                             applicable_controls=",".join(controls),
                             maxavail_policy="fixed" if spec.id in MAX_FIXED else
                             "up to two per family and target with a larger eligible cohort" if spec.family in MAX_FAMILIES
                             else "matched reference or common only",
                             scientific_hypothesis=f"Predictive contribution of {spec.family} features"))
        for key, formula, family in [
            ("J0", "target-specific original + N3", "joint"),
            ("J0M", "Movie PSC-SD + N3", "joint"),
            ("J0D", "D4 + N3", "joint"),
            ("J1/J2/J3/J4", "Selected E; selected E + N3; original + selected E; original + selected E + N3", "joint"),
            ("NR1", "Selected E features residualized from N3 within training, then PCA–ridge", "residual sensitivity"),
        ]:
            rows.append(dict(id=key, formula=formula, family=family, targets=",".join(TARGETS),
                             primary_cohort=COHORT, maxavail_policy="common only",
                             scientific_hypothesis="Imaging contribution conditional on non-imaging covariates"))
        table(self.directory / "experiment_registry.tsv", rows)
        write_json(self.directory / "selection_policy.json", dict(
            max_fixed=MAX_FIXED, max_families=MAX_FAMILIES, max_per_family=2,
            max_order=["positive matched reference improvement", "lower common-cohort MSE",
                       "more outer folds improved", "lower feature width", "configuration ID"],
            unequal_cohort_rule="evaluate eligible candidates only if availability exceeds the common cohort",
            joint_candidates="one pure-imaging model per target: lowest MSE among positive matched-reference improvements; if none, lowest MSE overall",
            residual_rule="selected emotional model improves matched original imaging in at least 3 folds and has negative paired delta MSE",
            recommendation="PROMISING requires conditional interval wholly below zero, >=4 fold wins, positive R², paired control and nuisance gains, and supporting maximum availability where applicable; exploratory for positive R² with nominal matched improvement; consistent degradation is not recommended",
            conditional_bootstrap=dict(replicates=BOOTSTRAPS, seed=SEED, strata="outer folds"),
            B2_alias="E0 reuses identical features, cohort, fit, and predictions"))

    def run(self, target, key, cohort, participants, experiment=None):
        experiment = experiment or self.current
        spec = self.specs[key]
        participants = set(participants)
        require(participants <= self.data.intersection(spec.blocks), f"Ineligible row in {key}/{cohort}")
        design_key = (target, key, roster_key(participants))
        if design_key in self.entries:
            return design_key
        result_base = self.results / target / spec.input_type / experiment
        path = result_base / self.job["job_id"]
        # A configuration may have multiple matched cohorts. The exact layout keeps
        # each job ID numeric, so name additional matched experiments by their roster.
        if path.exists() or any(s[0] == target and s[1] == key and e["experiment"] == experiment
                                for s, e in self.entries.items()):
            experiment = f"{experiment}_matched_{cohort}_{design_key[-1][:10]}"
            result_base = self.results / target / spec.input_type / experiment
            path = result_base / self.job["job_id"]
        print(f"{target} {key} {cohort} ({len(participants)} participants)", flush=True)
        used = None
        if self.source_jobs:
            candidates = [p for p in result_base.glob("*") if p.name in self.source_jobs]
            candidates += [p for p in result_base.parent.glob(experiment + "_matched_*/*") if p.name in self.source_jobs]
            for candidate in sorted(set(candidates), reverse=True):
                if (candidate / "completion.json").is_file() and read_json(candidate / "completion.json")["status"] == "PASS":
                    c = read_json(candidate / "config.json")
                    if c["participant_sha256"] == design_key[-1] and c["cohort"] == cohort:
                        used = candidate
                        break
        entry = dict(target=target, configuration=key, input_type=spec.input_type, family=spec.family,
                     experiment=experiment, cohort=cohort, n=len(participants), roster_sha256=design_key[-1],
                     imaging_width=spec.width, formula=spec.definition, path="", status="RUNNING")
        self.entries[design_key] = entry
        try:
            if used is None:
                require(self.args.mode != "aggregate", f"Missing saved result for {target}/{key}/{cohort}")
                actual_job = {**self.job, "experiment": experiment}
                write_result(path, self.data, spec, target, cohort, participants, actual_job, self.identity)
            else:
                path = used
            self.predictions[design_key] = verify_result(path, self.data, spec, target, cohort, participants)
            entry.update(status="PASS", path=os.path.relpath(path, self.directory), reused=used is not None,
                         experiment=path.parent.name, result_job_id=path.name)
        except Exception as exc:
            traceback.print_exc()
            entry.update(status="FAIL", path=os.path.relpath(path, self.directory), error=str(exc))
            self.failures.append(entry.copy())
            table(self.directory / "experiment_accounting.tsv", self.entries.values())
            raise
        return design_key

    def compare(self, candidate_key, reference_key, category):
        candidate, ref = self.entries[candidate_key], self.entries[reference_key]
        pair, folds, sites = paired(self.predictions[candidate_key], self.predictions[reference_key],
                                    {p: r["site"] for p, r in self.data.meta.items()})
        fields = dict(target=candidate["target"], cohort=candidate["cohort"],
                      candidate=candidate["configuration"], reference=ref["configuration"], category=category,
                      candidate_result=candidate["path"], reference_result=ref["path"],
                      roster_sha256=candidate["roster_sha256"])
        row = {**fields, **pair}
        self.comparisons.append(row)
        self.foldwise.extend({**fields, **r} for r in folds)
        self.sitewise.extend({**fields, **r} for r in sites)
        return row

    def evaluate(self, target, key, cohort, participants, experiment=None):
        cand = self.run(target, key, cohort, participants, experiment)
        spec = self.specs[key]
        extra = (primary_reference(target),) if spec.family in ("reconfiguration", "reconfiguration fusion") else ()
        refs = list(dict.fromkeys((reference(target, spec), *spec.refs, *extra)))
        for i, ref in enumerate(refs):
            if ref == key:
                continue
            ref_result = self.run(target, ref, cohort, participants, experiment)
            self.compare(cand, ref_result, "primary imaging" if i == 0 else "additional imaging")
        return cand

    def run_common(self):
        for target in TARGETS:
            for key in (*BASELINES, "N0", "N1", "N2", "N3"):
                self.evaluate(target, key, COHORT, self.data.common)
            for spec in self.emotions:
                self.evaluate(target, spec.id, COHORT, self.data.common)
            for spec in tuple(self.specs.values()):
                if not spec.counterpart:
                    continue
                participants = self.data.common & self.data.intersection(spec.blocks)
                require(participants, f"Control counterpart has no eligible participants: {spec.id}")
                label = COHORT if participants == self.data.common else f"control_{len(participants)}"
                if spec.control_family == "sensory" and spec.counterpart.startswith("E15"):
                    indices = [self.data.design[p] for p in sorted(participants)]
                    brightness_p = self.data.x["P_sensory"][indices]
                    brightness_n = self.data.x["N_sensory"][indices]
                    require(np.array_equal(brightness_p, brightness_n, equal_nan=True),
                            "Brightness contrast must be classified from actual saved features")
                    weights = self.data.control_support
                    pv = weights[weights.block.eq("P_sensory") & weights.participant_id.isin(participants)]
                    nv = weights[weights.block.eq("N_sensory") & weights.participant_id.isin(participants)]
                    require(pv.set_index("participant_id").sha256.sort_index().equals(
                            nv.set_index("participant_id").sha256.sort_index()), "Sensory weight identity")
                    roster = roster_key(participants)
                    reason = ("Identical Positive and Negative brightness weights and features. Contrast has zero "
                              "training rank when alone. With Movie PSC-SD, zero contrast columns provide no increment.")
                    self.entries[target, spec.id, roster] = dict(
                        target=target, configuration=spec.id, input_type=spec.input_type, family=spec.family,
                        experiment=self.current, cohort=label, n=len(participants), roster_sha256=roster,
                        imaging_width=spec.width, formula=spec.definition, path="", status="SKIPPED",
                        error=reason, emotional_counterpart=spec.counterpart)
                    self.control_metadata(target, spec, participants)
                    print(f"Skip {target}/{spec.id}: {reason}", flush=True)
                    continue
                cand = self.run(target, spec.counterpart, label, participants)
                ctrl = self.run(target, spec.id, label, participants)
                self.compare(cand, ctrl, "emotional versus control")
                self.control_metadata(target, spec, participants)

    def control_metadata(self, target, spec, participants):
        # The saved sensory weighting is identical for both valences. Its duplicates
        # remain explicit blocks since collapsing them changes ridge regularization.
        control = self.data.control_support
        original = self.specs[spec.counterpart]
        for block in sorted(spec.blocks):
            if "_" not in block or block.split("_")[0] not in BROAD:
                continue
            emotion, role = block.split("_")
            x = control[control.block.eq(block) & control.participant_id.isin(participants)]
            e = self.data.manifest[self.data.manifest.representation.eq(BLOCKS[emotion])
                                   & self.data.manifest.participant_id.isin(participants)]
            merged = x.merge(e[["participant_id", "ess", "episode_count", "retained_mass"]],
                             on="participant_id", validate="one_to_one", suffixes=("_control", "_emotion"))
            require(len(merged) == len(participants)
                    and np.allclose(merged.nominal_ess, merged.ess_emotion, atol=TOL),
                    "Mismatched emotional and control support metadata")
            ess_delta = merged.ess_control - merged.ess_emotion
            limitations = {
                "temporal": "Window length matches rounded uncensored ESS; retained support and ESS may differ.",
                "smooth": "Time reversal preserves uncensored shape and ESS; censoring can change retained support.",
                "sensory": "Positive HRF-filtered brightness controls one visual property; support and ESS are not matched.",
            }
            self.control_meta.append(dict(
                target=target, candidate=original.id, reference=spec.id, n=len(participants), block=block,
                emotion_features=original.definition, control_features=spec.definition,
                control_definition=x.definition.iloc[0], matching_limitations=limitations[role],
                cohort_sha256=roster_key(participants), control_weight_sha256=",".join(sorted(x.sha256.unique())),
                emotion_ess_median=merged.ess_emotion.median(), control_ess_median=merged.ess_control.median(),
                paired_ess_delta_median=ess_delta.median(), paired_ess_delta_min=ess_delta.min(),
                paired_ess_delta_max=ess_delta.max(), emotional_episodes_min=merged.episode_count.min(),
                emotional_episodes_median=merged.episode_count.median(),
                emotional_episodes_max=merged.episode_count.max(), control_episodes="unavailable",
                control_retained_positive_frames_median=x.retained_positive_frames.median(),
                control_retained_fraction_median=x.retained_fraction.median(),
                rest_matching="whole-Rest RMS only" if "R" in spec.blocks else "not applicable"))

    def common_rank(self, target, spec):
        key = (target, spec.id, roster_key(self.data.common))
        pred = self.predictions[key]
        row = next(r for r in self.comparisons if r["target"] == target and r["candidate"] == spec.id
                   and r["cohort"] == COHORT and r["category"] == "primary imaging")
        return (row["delta_mse"] >= 0, metrics(pred.observed, pred.predicted)["mse"],
                -row["folds_improved"], spec.width, spec.id)

    def run_max(self):
        for target in TARGETS:
            selections = set(MAX_FIXED)
            for family in MAX_FAMILIES:
                pool = [s for s in self.emotions if s.family == family]
                eligible = [s for s in pool if len(self.data.intersection(s.blocks)) > len(self.data.common)]
                ranked = sorted(eligible, key=lambda s: self.common_rank(target, s))
                chosen = {s.id for s in ranked[:2]}
                selections.update(chosen)
                for spec in pool:
                    self.selection.append(dict(target=target, configuration=spec.id, family=family,
                                               selected=spec.id in chosen,
                                               max_n=len(self.data.intersection(spec.blocks)),
                                               common_mse=self.common_rank(target, spec)[1],
                                               reason="selection rank" if spec in eligible else "already at maximum availability"))
            for key in MAX_FIXED:
                self.selection.append(dict(target=target, configuration=key, family=self.specs[key].family,
                                           selected=True, max_n=len(self.data.intersection(self.specs[key].blocks)),
                                           common_mse=self.common_rank(target, self.specs[key])[1], reason="prespecified"))
            table(self.directory / "maximum_availability_selection.tsv", self.selection)
            # Evaluate all nine imaging baseline identities once per distinct maximum-availability roster.
            for spec in [self.specs[k] for k in sorted(selections)]:
                eligible = self.data.intersection(spec.blocks)
                cohort = f"maxavail_{len(eligible)}"
                for baseline in BASELINES:
                    self.evaluate(target, baseline, cohort, eligible, self.max_experiment)
                self.evaluate(target, spec.id, cohort, eligible, self.max_experiment)

    def run_joint(self):
        for target in TARGETS:
            primary = primary_reference(target)
            select = min((s for s in self.emotions if s.blocks.isdisjoint({"S_M", "S_R"})
                         and s.family in ("individual amplitude", "amplitude combination",
                         "signed modulation", "absolute modulation", "relative modulation", "contrast",
                         "reconfiguration")), key=lambda s: self.common_rank(target, s))
            original = self.specs[primary]
            # Stable arm identities incorporate target and chosen representation.
            # An existing fusion with identical ordered terms supplies the J3 arm.
            joint0 = f"J0_{target}"
            self.specs[joint0] = replace(original, id=joint0, family="joint", nuisance="combined")
            r0 = self.run(target, joint0, COHORT, self.data.common)
            n3 = self.run(target, "N3", COHORT, self.data.common)
            single = self.run(target, select.id, COHORT, self.data.common)
            self.compare(r0, n3, "original imaging beyond nuisance")
            self.compare(r0, self.run(target, primary, COHORT, self.data.common), "nuisance beyond original imaging")
            appropriate = "B5" if select.family == "reconfiguration" else "E0"
            bases = [primary] + ([appropriate] if appropriate != primary else [])
            for base in bases:
                original = self.specs[base]
                terms = original.terms + select.terms
                matched_joint = r0
                if base != primary:
                    alt = f"J0_{target}_{base}"
                    self.specs[alt] = replace(original, id=alt, family="joint", nuisance="combined")
                    matched_joint = self.run(target, alt, COHORT, self.data.common)
                    self.compare(matched_joint, n3, "original imaging beyond nuisance")
                es = f"J2_{target}_{select.id}"
                self.specs[es] = replace(select, id=es, family="joint", nuisance="combined")
                e = self.run(target, es, COHORT, self.data.common)
                existing = next((s.id for s in self.emotions if s.terms == terms and not s.balanced), None)
                fusion = existing or f"J3_{target}_{base}_{select.id}"
                if existing is None:
                    self.specs[fusion] = replace(select, id=fusion, family="unadjusted joint selection",
                                                 name=f"{base}_{select.name}", terms=terms)
                f = self.run(target, fusion, COHORT, self.data.common)
                j = f"J4_{target}_{base}_{select.id}"
                self.specs[j] = replace(self.specs[fusion], id=j, family="joint", nuisance="combined")
                adj = self.run(target, j, COHORT, self.data.common)
                if base == primary:
                    self.compare(e, n3, "emotion beyond nuisance")
                    self.compare(e, single, "nuisance beyond emotion")
                self.compare(f, self.run(target, base, COHORT, self.data.common), "emotion beyond original")
                self.compare(f, single, "original beyond emotion")
                self.compare(adj, matched_joint, "emotion beyond original and nuisance")
                self.compare(adj, n3, "original and emotion beyond nuisance")
                self.compare(adj, f, "nuisance beyond original and emotion")
            row = next(r for r in self.comparisons if r["target"] == target and r["candidate"] == select.id
                       and r["category"] == "primary imaging" and r["cohort"] == COHORT)
            if row["delta_mse"] < 0 and row["folds_improved"] >= 3:
                key = f"NR1_{target}_{select.id}"
                self.specs[key] = replace(select, id=key, family="residual sensitivity",
                                          nuisance="combined", residual=True)
                result = self.run(target, key, COHORT, self.data.common)
                self.compare(result, single, "imaging nuisance residualization sensitivity")
                self.compare(result, n3, "residualized imaging versus nuisance")

    def repeat_leaders(self, summary):
        rows = []
        for target in TARGETS:
            common = summary[(summary.target == target) & (summary.cohort == COHORT)]
            leaders = [primary_reference(target)]
            for families in [("individual amplitude", "amplitude combination", "amplitude fusion"),
                             ("signed modulation", "absolute modulation", "relative modulation"),
                             ("reconfiguration", "reconfiguration fusion")]:
                best = common[common.family.isin(families)].sort_values(["mse", "configuration"]).iloc[0]
                leaders.append(best.configuration)
            for key in leaders:
                old = self.predictions[(target, key, roster_key(self.data.common))]
                again = fit(self.data, self.specs[key], target, self.data.common, False)[0]
                error = np.abs(old.predicted.to_numpy() - again.predicted.to_numpy()).max()
                require(old.participant_id.equals(again.participant_id) and old.components.equals(again.components)
                        and old.alpha.equals(again.alpha) and error <= TOL, f"Independent rerun failed: {target}/{key}")
                rows.append(dict(target=target, configuration=key, n=len(again),
                                 max_absolute_error=error, tolerance=TOL, status="PASS"))
        table(self.directory / "configuration_reproducibility.tsv", rows)
        return rows

    def summarize(self, complete):
        base_columns = ["target", "cohort", "candidate", "reference", "category", "candidate_result",
                        "reference_result", "roster_sha256", "n", "delta_mse", "delta_r2", "ci_low", "ci_high",
                        "delta_r2_ci_low", "delta_r2_ci_high", "folds_improved"]
        rows = []
        for key, p in self.predictions.items():
            entry = self.entries[key]
            rows.append({**entry, **metrics(p.observed, p.predicted)})
        summary = pd.DataFrame(rows)
        pairs = pd.DataFrame(self.comparisons) if self.comparisons else pd.DataFrame(columns=base_columns)
        tables = {
            "experiment_accounting": pd.DataFrame(self.entries.values()),
            "performance_summary": summary, "paired_uncertainty_intervals": pairs,
            "foldwise_comparisons": pd.DataFrame(self.foldwise), "sitewise_comparisons": pd.DataFrame(self.sitewise),
            "matched_baseline_comparisons": pairs[pairs.category.isin(["primary imaging", "additional imaging"])],
            "nuisance_incremental_comparisons": pairs[~pairs.category.isin(
                ["primary imaging", "additional imaging", "emotional versus control"])],
        }
        controls = pairs[pairs.category.eq("emotional versus control")]
        if self.control_meta:
            support = pd.DataFrame(self.control_meta)
            controls = controls.merge(support, on=["target", "candidate", "reference", "n"], validate="one_to_many")
            controls["comparison_status"] = "PASS"
            skipped = [dict(target=r["target"], candidate=r["emotional_counterpart"], reference=r["configuration"],
                            n=r["n"], cohort=r["cohort"], category="emotional versus control",
                            comparison_status="SKIPPED", reason=r["error"])
                       for r in self.entries.values() if r["status"] == "SKIPPED"]
            if skipped:
                skipped = pd.DataFrame(skipped).merge(support, on=["target", "candidate", "reference", "n"],
                                                      validate="one_to_many")
                controls = pd.concat([controls, skipped], ignore_index=True)
        tables["emotional_control_comparisons"] = controls
        primary = pairs[pairs.category.eq("primary imaging")]
        core = summary[summary.cohort.eq(COHORT)]
        chosen_max = {(r["target"], r["configuration"]) for r in self.selection if r["selected"]}
        requested = [(t, key) in chosen_max for t, key in zip(summary.target, summary.configuration)]
        maxavail = summary[summary.cohort.str.startswith("maxavail") & np.asarray(requested)]
        cols = ["target", "configuration", "n", "mse", "r2", "mae", "pearson"]
        max_table = core[cols].merge(maxavail[cols], on=["target", "configuration"],
                                    suffixes=("_common", "_maxavail"), validate="one_to_one")
        if len(max_table):
            p = primary[primary.cohort.str.startswith("maxavail")
                        & primary.candidate.isin(maxavail.configuration)].rename(
                            columns={"candidate": "configuration", "n": "n_maxavail"})
            max_keys = ["target", "configuration", "n_maxavail"]
            max_table = max_table.merge(p[max_keys + ["reference", "delta_mse", "ci_low", "ci_high",
                                                      "folds_improved"]], on=max_keys, validate="one_to_one")
            require(len(max_table) == len(maxavail), "Missing primary matched pairs for selected follow-up models")
        tables["common_vs_maxavail_summary"] = max_table
        for name, frame in tables.items():
            frame.to_csv(self.directory / (name + ".tsv"), sep="\t", index=False)
        if not complete:
            return
        expected = {(t, s.id) for t in TARGETS for s in self.emotions}
        found = set(zip(core.target, core.configuration))
        require(expected <= found, f"Missing primary configurations {expected - found}")
        for target in TARGETS:
            for key in (*BASELINES, "N0", "N1", "N2", "N3"):
                require((target, key) in found, f"Missing mandatory baseline: {target}/{key}")
            require(set(MAX_FIXED) <= set(maxavail.loc[maxavail.target.eq(target), "configuration"]),
                    f"Missing maximum availability configuration for {target}")
        n_control = sum(r["category"] == "emotional versus control" for r in self.comparisons)
        n_skipped = sum(r["status"] == "SKIPPED" for r in self.entries.values())
        require(n_control + n_skipped == len(TARGETS) * sum(bool(s.counterpart) for s in self.specs.values()),
                "Control accounting")
        repeat = self.repeat_leaders(summary)
        recommendations = self.recommend(core, pairs, max_table)
        recommendations.to_csv(self.directory / "recommended_configurations.tsv", sep="\t", index=False)
        plots(self.directory, core, pairs, max_table, self.predictions, self.data.common, recommendations)
        self.report(core, summary, pairs, max_table, recommendations, repeat)

    def recommend(self, core, pairs, max_table):
        rows = []
        common = pairs[pairs.cohort.eq(COHORT)]
        for target in TARGETS:
            selected = core[(core.target == target) & core.configuration.isin([s.id for s in self.emotions])]
            for rank, row in enumerate(selected.sort_values(["mse", "imaging_width", "configuration"]).itertuples(), 1):
                comparisons = common[(common.target == target) & (common.candidate == row.configuration)]
                primary = comparisons[comparisons.category.eq("primary imaging")].iloc[0]
                controls = comparisons[comparisons.category.eq("emotional versus control")]
                control_gain = len(controls) == len(FAMILIES) and controls.delta_mse.lt(0).all()
                nuisance = common[(common.target == target)
                                  & common.category.eq("emotion beyond original and nuisance")
                                  & common.candidate.str.endswith("_" + row.configuration)]
                nuisance_gain = len(nuisance) > 0 and nuisance.delta_mse.lt(0).all()
                max_result = max_table[(max_table.target == target)
                                       & (max_table.configuration == row.configuration)]
                available_n = len(self.data.intersection(self.specs[row.configuration].blocks))
                enough_max = available_n == row.n or (len(max_result) > 0 and max_result.delta_mse.iloc[0] < 0)
                if primary.ci_high < 0 and primary.folds_improved >= 4 and row.r2 > 0 and control_gain and nuisance_gain and enough_max:
                    label = "PROMISING"
                elif primary.delta_mse < 0 and row.r2 > 0:
                    label = "EXPLORATORY"
                elif primary.ci_low > 0 or (primary.folds_improved <= 1 and primary.delta_mse > 0):
                    label = "NOT_RECOMMENDED"
                else:
                    label = "NO_INCREMENTAL_EVIDENCE"
                rows.append(dict(target=target, rank=rank, configuration=row.configuration, classification=label,
                                 n=row.n, available_n=available_n, formula=row.formula, r2=row.r2, mse=row.mse,
                                 mae=row.mae, pearson=row.pearson, reference=primary.reference,
                                 delta_mse=primary.delta_mse, ci_low=primary.ci_low, ci_high=primary.ci_high,
                                 folds_improved=primary.folds_improved, control_pairs=len(controls),
                                 controls_improved=int(controls.delta_mse.lt(0).sum()),
                                 nuisance_improvement="yes" if nuisance_gain else "no" if len(nuisance) else "unavailable",
                                 maxavail_delta_mse=max_result.delta_mse.iloc[0] if len(max_result) else np.nan,
                                 result_path=row.path))
        return pd.DataFrame(rows)

    def report(self, core, summary, pairs, max_table, rec, repeat):
        d = self.directory
        sections = []
        def section(title, body):
            sections.append(f"## {title}\n\n{body}")
        def markdown(frame, cols=None):
            x = frame[cols] if cols else frame
            header = list(x.columns)
            def safe(v):
                if pd.isna(v):
                    return "—"
                return (f"{v:.6f}" if isinstance(v, float) else str(v)).replace("|", "\\|")
            return "\n".join(["| " + " | ".join(header) + " |",
                              "| " + " | ".join(["---"] * len(header)) + " |",
                              *("| " + " | ".join(map(safe, row)) + " |" for row in x.itertuples(index=False, name=None))])
        all_metrics = ["target", "configuration", "n", "formula", "r2", "mse", "rmse", "mae", "pearson", "spearman", "results"]
        linked = core.assign(results=core.path.map(lambda p: f"[files]({p}/)"))
        primary = pairs[pairs.category.eq("primary imaging")]
        top = rec.groupby("target", sort=False).head(3)
        section("Executive summary", f"The study completed {len(summary)} unique target, configuration and roster fits with "
                f"{int(summary.n.sum()):,} held-out predictions. Both outcomes used the same {len(self.data.common)}-participant "
                "primary development cohort. The matched benchmarks are E0 for externalizing and B5 (D4) for internalizing. "
                "Rest-to-Movie configurations also use B5 as their direct reference.\n\n"
                + markdown(top, ["target", "configuration", "classification", "r2", "delta_mse", "ci_low", "ci_high", "folds_improved"])
                + ("\n\nNo emotional configuration met the prespecified PROMISING criteria."
                   if not rec.classification.eq("PROMISING").any() else ""))
        section("Research objective", "Does BOLD amplitude conditioned on annotated movie emotion improve original-scale "
                "externalizing or internalizing prediction over PSC-SD and non-imaging references?")
        section("Production representation provenance", "Emotion RMS uses verified production job 8855623 and W2 coefficients. "
                f"The production report SHA-256 is `{PRODUCTION_HASHES['report.md']}`. The source contains 2,157 completed emotional RMS "
                "representations and 88 unsupported emotion–participant decisions. Predictions use saved parcel summaries. "
                "Movie and Rest PSC-SD retain the original rank-adjusted definitions. Comparable whole-run RMS is on the "
                "same amplitude scale as emotion RMS.\n\n" + markdown(pd.DataFrame(self.data.feature_qc)))
        section("Cohorts and frozen cross-validation", "All 449 frozen development participants have both targets and original "
                "baseline blocks. The all-five intersection contains 390. Intersections for broad valence and specific emotion "
                "are 425 and 395. The historical 427 are the archived RGB-common members. Secondary eligibility follows production "
                "manifest status and required feature blocks. Each run restricts the five outer and four inner frozen folds by "
                "intersection. The participant manifest and fold-site table in each result identify train and held assignments "
                "and site counts. The evaluation excluded reserve targets and imaging.\n\n"
                + markdown(pd.DataFrame(self.data.control_support.groupby("block").eligible.sum()).reset_index()))
        section("Historical baseline reproduction", "Tolerance was 1e−10 absolute per held prediction, with identical "
                "participants, outcomes, folds and selected parameters. Comparisons include original Movie PSC-SD, D4, "
                "and archived demographics/combined nuisance baselines on both historical rosters.\n\n"
                + markdown(pd.read_csv(d / "reproduction_verification.tsv", sep="\t"),
                           ["configuration", "n", "r2", "max_absolute_error", "selected_match", "status"]))
        section("Feature definitions and PCA–ridge methodology", "S_M and S_R are original Movie and Rest PSC-SD. M and R "
                "are comparable whole-Movie and whole-Rest RMS. P, N, H, A and X denote the five emotions. D4 is "
                "`abs(S_M - S_R)` after parcel extraction. Every anatomical block interleaves mean, RMS for each of the "
                "63 frozen parcels in atlas order. Shared-mask empty parcels retain missing values. Each inner or outer "
                "training partition determines median imputation, with sklearn's zero fill for all-missing training features, "
                "and standardization, followed by deterministic full-SVD PCA without whitening. Candidate PCs are "
                "8, 16, 24, 32, 64, limited by dimensions and numerical rank. Ridge alphas are 0.01, 0.1, 1, 10, 100, "
                "1000. Select minimum pooled original-scale squared error, breaking ties in ascending PC, then alpha order. "
                "Refit on outer training with the selected dimension. Balanced fusion scales the standardized S_M block by "
                "1/√126 and the complete emotional family by 1/√(126 × number of emotional blocks). Relative modulation uses "
                "a parcel/statistic training-only first percentile of finite M above 1e−8 PSC, with 1e−8 as the absolute "
                "floor. M at or below 1e−8 and nonfinite M are missing. Larger valid M below the fitted percentile are clipped. "
                "Per-split floor and clipping counts are saved.\n\n"
                "[Complete experiment registry](experiment_registry.tsv) · [Execution accounting](experiment_accounting.tsv) "
                "· [Frozen adaptive selection policy](selection_policy.json)")
        for title, names in [
            ("E0–E5 individual amplitudes", ("individual amplitude",)),
            ("E6–E8 emotional combinations", ("amplitude combination",)),
            ("E9–E11 Movie PSC-SD fusion", ("amplitude fusion",)),
            ("E12–E14 emotional modulation", ("signed modulation", "absolute modulation", "relative modulation")),
            ("E15 emotional-context contrasts", ("contrast",)),
            ("E16–E17 Rest-to-Movie reconfiguration", ("reconfiguration", "reconfiguration fusion")),
            ("Mandatory imaging baselines", ("baseline",)),
            ("Demographic and nuisance baselines", ("non-imaging",)),
        ]:
            frame = linked[linked.family.isin(names)]
            if title.startswith("E0"):
                frame = pd.concat([linked[linked.configuration.eq("E0")], frame])
            section(title, markdown(frame, all_metrics))
        section("Temporal and sensory controls",
                "The centered temporal window matches rounded uncensored emotional ESS; its achieved censor-adjusted ESS can differ. "
                "The time reversal preserves uncensored weight shape and ESS, with different timing and potentially different censor "
                "effects. The sensory control weights the positive part of HRF-filtered brightness and addresses one sensory confound. "
                "E16/E17 control counterparts subtract whole-Rest RMS, with support-matched Rest controls deferred. "
                "Comparable controls exist for broad-valence configurations and corresponding individual P/N amplitudes. "
                "Specific-emotion and all-five results lack fully matched controls. Control episode counts are unavailable, "
                "while the saved manifest supports emotional episode counts. The Positive and Negative brightness "
                "weight vectors and anatomical features are identical on the matched roster. The E15 brightness contrast has "
                "zero rank and adds only zero columns after imputation when fused with S_M. Eight such control entries were "
                "recorded as skipped across the two targets. The valid temporal and smooth contrasts were evaluated.\n\n"
                + markdown(pairs[pairs.category.eq("emotional versus control")],
                           ["target", "candidate", "reference", "n", "delta_mse", "ci_low", "ci_high", "folds_improved"])
                + "\n\n[Support, temporal matching and Kish ESS](emotional_control_comparisons.tsv)")
        section("Incremental imaging analyses", "N0 uses age, reported sex and their interaction. N1 uses Rest/Movie mean "
                "FD, retained-frame counts and shared-mask voxel count and fraction. N2 uses frozen site and acquisition grouping "
                "when acquisition varies within site. N3 reproduces the archived combined block in its original column order. "
                "Constant or unseen categorical levels carry no training effect. Nuisance and joint fits retain the archived "
                "broader alpha grid (0.01, 0.1, 1, 10, 30, 100, 300, 1000, 3000, 10000). Standardized nuisance data are "
                "appended after imaging PCA in joint models. The residualized sensitivity follows the archive by removing "
                "Ridge(α=1) training-estimated nuisance effects from standardized imaging, then fitting PCA–ridge to the "
                "original outcome. The joint model is the conditional incremental test.\n\n"
                + markdown(pairs[~pairs.category.isin(["primary imaging", "additional imaging", "emotional versus control"])],
                           ["target", "candidate", "reference", "category", "n", "delta_mse", "ci_low", "ci_high", "folds_improved"]))
        section("Common versus maximum availability", "Matched references are refit on each exact participant set. "
                "The maximum-availability cohorts overlap with the common cohort. Fixed candidates and the two eligible "
                "leaders per prespecified family follow the archived selection table for this run. All-five models already "
                "use their maximum availability.\n\n" + markdown(max_table)
                + "\n\n[Candidate selections and reasons](maximum_availability_selection.tsv)")
        section("Paired uncertainty and outer-fold consistency", "Delta MSE is candidate minus reference. Negative values "
                "favor the candidate. Delta R² is candidate minus reference. The 95% intervals resample participants within "
                "each outer held-out fold for 5,000 seeded replicates and are conditional on the fitted out-of-fold predictions. "
                "Site-stratified performance and leave-one-participant effects are descriptive. Five folds give limited "
                "evidence about training-sample variation.\n\n"
                + markdown(primary[primary.cohort.eq(COHORT)], ["target", "candidate", "reference", "n", "delta_mse",
                  "delta_r2", "ci_low", "ci_high", "folds_improved"])
                + "\n\n[Paired intervals and influence](paired_uncertainty_intervals.tsv) · "
                  "[Per-fold contrasts](foldwise_comparisons.tsv) · [Site contrasts](sitewise_comparisons.tsv)")

        result_sections = [
            ("Primary original baseline", None), ("Best individual amplitude", ("individual amplitude",)),
            ("Best combination", ("amplitude combination",)), ("Best fusion", ("amplitude fusion",)),
            ("Best signed modulation", ("signed modulation",)), ("Best absolute modulation", ("absolute modulation",)),
            ("Best relative modulation", ("relative modulation",)), ("Best contrast", ("contrast",)),
            ("Best emotional reconfiguration", ("reconfiguration",)),
            ("Best original plus emotional reconfiguration", ("reconfiguration fusion",)),
            ("Best emotional nuisance-adjusted model", ("joint",)),
        ]
        for target in TARGETS:
            leaders = []
            for label, families in result_sections:
                same_target = core[core.target.eq(target)]
                choices = same_target[same_target.configuration.eq(primary_reference(target))] if families is None else same_target[same_target.family.isin(families)]
                if families == ("joint",):
                    choices = choices[choices.configuration.str.startswith(("J2_", "J4_"))]
                best = choices.sort_values(["mse", "configuration"]).iloc[0]
                matches = pairs[(pairs.target == target) & pairs.cohort.eq(COHORT) & pairs.candidate.eq(best.configuration)]
                category = ("emotion beyond original and nuisance" if best.configuration.startswith("J4_")
                            else "emotion beyond nuisance" if best.configuration.startswith("J2_") else "primary imaging")
                comp = matches[matches.category.eq(category)].iloc[0]
                leaders.append(dict(group=label, **best[["configuration", "n", "formula", "r2", "mse", "mae", "pearson"]].to_dict(),
                                    reference=comp.reference, delta_mse=comp.delta_mse,
                                    ci_low=comp.ci_low, ci_high=comp.ci_high, folds_improved=comp.folds_improved))
            frame = pd.DataFrame(leaders)
            table(d / f"{target}_primary_results.tsv", leaders)
            section(f"Best-performing {target} configurations", markdown(frame))
        section("Recommended configurations and recreation",
                markdown(top, ["target", "rank", "configuration", "classification", "available_n", "formula",
                               "r2", "delta_mse", "folds_improved", "controls_improved", "control_pairs",
                               "nuisance_improvement", "maxavail_delta_mse"])
                + "\n\n[All classifications and relative result paths](recommended_configurations.tsv). The "
                "feature_definition.json, config.json and selected_hyperparameters.tsv in each result give the exact feature "
                "terms, cohort identity, settings and per-fold selections. Reproduce using the same validation script and wrapper, "
                "`--mode single --target TARGET --input-type INPUT_TYPE --cohort common_390`, with an explicit experiment name. "
                "The stored source hashes identify the original tables. Method selections remain exploratory until independent validation.")
        section("Scientific interpretation and limitations", self.interpret(core, pairs, rec))
        section("Negative findings and deferred approaches", "All registered primary variants appear in the tables above, "
                "including degradations. The experiment deferred independent reserve evaluation, p-factor, additional control maps, "
                "support-matched Rest, and the optional specific-emotion contrast and adaptive family selection.")
        section("Computational accounting", f"CPU-only Slurm job `{self.job['job_id']}`. Wall time through report generation "
                f"was {time.monotonic()-self.started:.1f} seconds. [Scheduler accounting](scheduler_accounting.tsv) is populated "
                "after the scheduler records terminal status.")
        section("Protected artifact integrity", "The archived and production inputs were mounted from the shared project path. "
                "The validation code wrote under the validation directory. Before/after hashes cover consumed frozen inputs and "
                "results; development imaging maps and masks were checked against the production inventory by file metadata without "
                "rereading image contents. [Protected artifact verification](protected_artifact_verification.tsv).")
        section("Final verification status", f"All {len(repeat)} independent bounded configuration reruns passed. "
                "Saved predictions were independently checked for membership, outcome and fold identity, unique OOF coverage, "
                "hyperparameter selection, and metric consistency. [Configuration reruns](configuration_reproducibility.tsv) · "
                "[Completion record](completion.json).")
        (d / "report.md").write_text("# HBN fMRI emotion-aware anatomical PCA–ridge validation\n\n"
                                    + "\n\n".join(sections) + "\n")

    def interpret(self, core, pairs, rec):
        lines = []
        for target in TARGETS:
            t = core[core.target.eq(target)]
            a = rec[rec.target.eq(target)]
            p = pairs[(pairs.target == target) & (pairs.cohort == COHORT)]
            training_mean = t[t.configuration.eq("B0")].mse.iloc[0]
            better_mean = int(a.mse.lt(training_mean).sum())
            leads = a.iloc[0]
            control = p[(p.candidate == leads.configuration) & p.category.eq("emotional versus control")]
            n = p[p.category.eq("emotion beyond original and nuisance")]
            families = []
            for group, names in [("amplitude", ("individual amplitude", "amplitude combination")),
                                 ("PSC-SD fusion", ("amplitude fusion",)),
                                 ("modulation", ("signed modulation", "absolute modulation", "relative modulation")),
                                 ("reconfiguration", ("reconfiguration", "reconfiguration fusion"))]:
                best = t[t.family.isin(names)].sort_values(["mse", "configuration"]).iloc[0]
                row = p[p.candidate.eq(best.configuration) & p.category.eq("primary imaging")].iloc[0]
                families.append((group, best, row))
            lines.append(f"- **{target.capitalize()}**. {better_mean} of {len(a)} emotional configurations beat the training mean. "
                         + " ".join(f"Best {group} was {best.configuration} (R² {best.r2:.5f}, ΔMSE {row.delta_mse:+.5f} "
                                    f"versus {row.reference})." for group, best, row in families)
                         + f" The best modulation MSE was {families[2][1].mse:.5f}, compared with "
                           f"{families[0][1].mse:.5f} for the best amplitude model."
                         + (f" The lowest-MSE emotional configuration, {leads.configuration}, beat "
                            f"{int(control.delta_mse.lt(0).sum())} of {len(control)} available counterpart controls."
                            if len(control) else f" The lowest-MSE emotional configuration, {leads.configuration}, has no direct saved control.")
                         + (f" The best incremental joint ΔMSE versus original imaging plus nuisance was {n.delta_mse.min():+.5f}."
                            if len(n) else ""))
        return ("\n".join(lines) + "\n\nExact participant-specific movie playback timing remains unverified. The W2 RMS features "
                "measure BOLD amplitude in annotated contexts. Phase 2 found strong redundancy with PSC-SD and temporal and "
                "sensory controls. The brightness weighting leaves other audiovisual explanations open. Ranking a large set of "
                "correlated models and selecting follow-ups on the same development cohort introduces optimism. The findings "
                "describe predictive associations conditional on this cohort and these splits, with no causal inference.")


def plots(directory, core, pairs, max_table, predictions, participants, rec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = directory / "plots"
    dest.mkdir()
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200, "pdf.fonttype": 42})
    colors = dict(externalizing="#21618c", internalizing="#a9432f")

    def save(fig, name):
        fig.savefig(dest / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    def zero(ax, vertical=False):
        if vertical:
            ax.axvline(0, c=".47", lw=.75, zorder=0)
        else:
            ax.axhline(0, c=".47", lw=.75, zorder=0)

    def axial(title):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        fig.suptitle(title)
        return fig, axes

    common = pairs[pairs.cohort.eq(COHORT)]
    for target in TARGETS:
        t = core[(core.target == target) & core.configuration.str.match(r"^E\d")]
        t = t.sort_values("configuration", key=lambda s: s.str.extract(r"^E(\d+)")[0].astype(int)*100
                          + s.str.extract(r"([a-z])$")[0].map(lambda x: ord(x)-96 if isinstance(x, str) else 0))
        fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
        ax.bar(t.configuration, t.r2, color=colors[target], width=.7)
        baseline = core[(core.target == target) & core.configuration.eq("B0")].r2.iloc[0]
        ax.axhline(baseline, ls="--", c=".3", label="Training mean")
        ax.tick_params(axis="x", labelrotation=65)
        ax.set(title=f"{target.capitalize()} ({len(participants)} participants)", ylabel="Pooled held-out R²")
        ax.legend(frameon=False)
        zero(ax)
        save(fig, f"pooled_r2_{target}")

    fig, axes = axial("Common-cohort models by representation family")
    for target, ax in zip(TARGETS, axes):
        t = rec[rec.target.eq(target)].merge(core[["target", "configuration", "family"]],
                                           on=["target", "configuration"])
        for i, (family, group) in enumerate(t.groupby("family", sort=False)):
            ax.scatter(np.tile(i, len(group)), group.r2, s=19, color=colors[target], alpha=.65)
        ax.set(xticks=range(t.family.nunique()), xticklabels=t.family.unique(), ylabel="Pooled held-out R²",
               title=f"{target.capitalize()} (n={len(participants)})")
        ax.tick_params(axis="x", labelrotation=65)
        mean = core[(core.target == target) & core.configuration.eq("B0")].r2.iloc[0]
        ax.axhline(mean, ls="--", c=".3", label="Training mean")
        ax.legend(frameon=False)
        zero(ax)
    save(fig, "performance_by_family")

    for quantity, name in [("all", "matched_delta_mse"), ("leaders", "leading_uncertainty"),
                           ("folds", "outer_fold_consistency"), ("control", "emotional_vs_controls"),
                           ("nuisance", "nonimaging_and_joint")]:
        fig, axes = axial(name.replace("_", " ").capitalize())
        for target, ax in zip(TARGETS, axes):
            leaders = rec[rec.target.eq(target)].head(6)
            c = common[common.target.eq(target)]
            if quantity == "all":
                x = c[c.category.eq("primary imaging") & c.candidate.isin(rec.configuration)]
                ax.bar(range(len(x)), x.delta_mse, color=colors[target])
                ax.set(xticks=range(len(x)), xticklabels=x.candidate, ylabel="ΔMSE")
                ax.tick_params(axis="x", labelrotation=90, labelsize=6)
                zero(ax)
            elif quantity == "leaders":
                ax.errorbar(leaders.delta_mse, leaders.configuration,
                            xerr=[leaders.delta_mse-leaders.ci_low, leaders.ci_high-leaders.delta_mse],
                            fmt="o", c=colors[target], capsize=3)
                ax.set(xlabel="ΔMSE and 95% paired interval")
                zero(ax, True)
            elif quantity == "folds":
                f = pd.read_csv(directory / "foldwise_comparisons.tsv", sep="\t")
                for key in leaders.configuration:
                    x = f[f.target.eq(target) & f.cohort.eq(COHORT) & f.candidate.eq(key)
                          & f.category.eq("primary imaging")]
                    ax.plot(x.outer_fold, x.delta_mse, "o-", label=key, alpha=.8)
                ax.set(xlabel="Frozen outer fold", ylabel="ΔMSE", xticks=np.arange(1, 6))
                ax.legend(ncol=2, frameon=False, fontsize=8)
                zero(ax)
            elif quantity == "control":
                c = c[c.category.eq("emotional versus control")]
                for role, color in zip(FAMILIES, ("#21618c", "#378664", "#a9432f")):
                    x = c[c.reference.str.startswith("C_" + role)]
                    ax.scatter(x.delta_mse, x.candidate, s=20, label=role, c=color, alpha=.8)
                ax.set(xlabel="Emotional minus control MSE")
                ax.legend(frameon=False, fontsize=8)
                zero(ax, True)
            else:
                t = core[core.target.eq(target)]
                x = t[t.family.isin(["non-imaging", "joint"]) | t.configuration.isin(["B0", primary_reference(target)])]
                labels = x.configuration.str.replace(f"_{target}", "", regex=False)
                ax.barh(labels, x.r2, color=colors[target])
                ax.set(xlabel="Pooled held-out R²")
                zero(ax, True)
            ax.set_title(f"{target.capitalize()} (n={len(participants)})")
        save(fig, name)

    fig, axes = axial("Overlapping common and maximum-availability cohorts")
    for target, ax in zip(TARGETS, axes):
        t = max_table[max_table.target.eq(target)].sort_values("r2_common", ascending=False).head(9)
        labels = [f"{k} (n={n})" for k, n in zip(t.configuration, t.n_maxavail)]
        for y, (_, row) in enumerate(t.iterrows()):
            ax.plot([row.r2_common, row.r2_maxavail], [y, y], c=".70")
        ax.scatter(t.r2_common, range(len(t)), label=f"Common (n={len(participants)})", c=".35")
        ax.scatter(t.r2_maxavail, range(len(t)), label="Maximum availability", c=colors[target])
        ax.set(yticks=range(len(t)), yticklabels=labels, xlabel="Pooled held-out R²", title=target.capitalize())
        ax.legend(frameon=False)
        zero(ax, True)
    save(fig, "common_vs_maximum_availability")

    fig, axes = axial("Observed and predicted original-scale outcomes")
    for target, ax in zip(TARGETS, axes):
        key = rec.loc[rec.target.eq(target), "configuration"].iloc[0]
        p = predictions[(target, key, roster_key(participants))]
        ax.scatter(p.observed, p.predicted, s=11, alpha=.43, color=colors[target], linewidth=0)
        low = min(p.observed.min(), p.predicted.min())
        high = max(p.observed.max(), p.predicted.max())
        ax.plot([low, high], [low, high], "--", lw=.8, color=".5")
        ax.set(xlabel="Observed", ylabel="Held-out prediction", title=f"{target.capitalize()} · {key} (n={len(p)})",
               xlim=(low, high), ylim=(low, high), aspect="equal")
    save(fig, "observed_vs_predicted")


def file_snapshot(data):
    path = data.production / "protected_artifact_verification.tsv"
    records = pd.read_csv(path, sep="\t", keep_default_na=False)
    require(records.verified.eq("PASS").all() and set(records.participant_id) <= set(data.ids) | {""},
            "Protected production inventory is not development-restricted")
    paths = set(Path(s) for s in records.path)
    paths.update(data.map_files)
    paths.update(data.processing_records)
    for p in data.people.values():
        paths.update(Path(p[k]) for k in ("rest", "movie", "mask"))
    snapshot = {}
    for p in sorted(paths):
        info = p.stat()
        snapshot[str(p)] = (info.st_size, info.st_mtime_ns, info.st_ino)
    return snapshot


def verify_protected(data, before, directory):
    after = file_snapshot(data)
    rows = [dict(path=p, check="production receipt and unchanged file metadata",
                 status="PASS" if after.get(p) == v else "FAIL") for p, v in before.items()]
    rows.extend(dict(path=p, check="before/after SHA-256",
                     status="PASS" if digest(data.root / p) == sha else "FAIL")
                for p, sha in data.identities.items())
    for p, delim, fields in [
        (PHENOTYPE, "\t", ["age", "sex"]),
        (MOTION, ",", [f"{c}_{f}" for c in ("rest", "movie") for f in ("mean_fd", "usable_frames")]),
    ]:
        found = {}
        read_fields(data.root / p, delim, fields, set(data.ids), found)
        path = str(data.root / p)
        rows.append(dict(path=path, check="before/after hash of selected development metadata only",
                         status="PASS" if found[path] == data.selected_fields[path] else "FAIL"))
    table(directory / "protected_artifact_verification.tsv", rows)
    require(all(r["status"] == "PASS" for r in rows) and before.keys() == after.keys(), "Protected artifact changed")


def scheduler_receipt(directory, jobs):
    jobs = sorted(set(jobs), key=int)
    fields = "JobIDRaw,JobName,Account,Partition,State,ElapsedRaw,AllocCPUS,CPUTimeRAW,AllocTRES,ExitCode"
    result = subprocess.check_output(["sacct", "-X", "-P", "-n", "-j", ",".join(jobs), "-o", fields], text=True)
    rows = list(csv.DictReader(io.StringIO(fields.replace(",", "|") + "\n" + result), delimiter="|"))
    require({r["JobIDRaw"] for r in rows} == set(jobs)
            and all(r["State"].split()[0] in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
                "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"} for r in rows), "Slurm accounting pending")
    require(not any("gpu" in (r["AllocTRES"] or "").lower() for r in rows), "Unexpected GPU allocation")
    hours = sum(int(r["CPUTimeRAW"] or 0) for r in rows)/3600
    require(hours <= 10, f"Allocated CPU cap exceeded: {hours}")
    table(directory / "scheduler_accounting.tsv", rows)
    completion = read_json(directory / "completion.json")
    completion.update(scheduler_postflight="PASS", cpu_core_hours=hours, gpu_used=False,
                      accounted_job_ids=jobs)
    report = directory / "report.md"
    if report.is_file():
        content = report.read_text()
        marker = "Wall time through report generation"
        if marker not in content:
            marker = "Allocated CPU time across Slurm jobs"
        start = content.index(marker)
        end = content.index("\n\n", start)
        update = (f"Allocated CPU time across Slurm jobs {', '.join(jobs)} was **{hours:.6f} core-hours**. "
                  "GPU allocation was zero. [Scheduler accounting](scheduler_accounting.tsv).")
        report.write_text(content[:start] + update + content[end:])
        completion["report_sha256"] = digest(report)
    write_json(directory / "completion.json", completion)
    print("Scheduler postflight", jobs, "CPU core-hours", hours, "GPU usage zero")


def args_for_run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "single", "common", "max", "aggregate", "receipt"),
                        default=os.getenv("MODE", "full"))
    parser.add_argument("--target", choices=TARGETS, default=os.getenv("TARGET", TARGET))
    parser.add_argument("--input-type", default=os.getenv("INPUT_TYPE", INPUT_TYPE))
    parser.add_argument("--cohort", default=os.getenv("COHORT", COHORT))
    parser.add_argument("--n-subjects", type=int, default=os.getenv("N_SUBJECTS", N_SUBJECTS))
    parser.add_argument("--source-job", action="append", default=[])
    parser.add_argument("--max-experiment", default=os.getenv("MAX_EXPERIMENT_NAME", "emotion_benchmark_maxavail_v01"))
    parser.add_argument("--common-experiment", default=os.getenv("COMMON_EXPERIMENT_NAME", "emotion_benchmark_common_v01"))
    parser.add_argument("--receipt-job")
    return parser.parse_args()


def main():
    args = args_for_run()
    root = Path(os.getenv("ROOT", "/scratch/taosif/HBN_FMRI"))
    experiment = os.environ["EXPERIMENT_NAME"]
    base = root / "models/emotion_aware_regression/validation/results/comparison"
    for name in (experiment, args.max_experiment, args.common_experiment):
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name), "Invalid experiment name")
    for ident in [*args.source_job, *([args.receipt_job] if args.receipt_job else [])]:
        require(ident.isdecimal(), "Job identities must be Slurm job numbers")
    if args.mode == "receipt":
        require(args.receipt_job, "--receipt-job is required")
        scheduler_receipt(base / experiment / args.receipt_job, [args.receipt_job, *args.source_job])
        return
    job_id = os.environ["SLURM_JOB_ID"]
    require(job_id.isdecimal() and not os.getenv("SLURM_ARRAY_JOB_ID"), "Single numeric Slurm allocation required")
    directory = base / experiment / job_id
    require(directory.is_dir() and (directory / "log.txt").is_file(), "Use the Slurm wrapper")
    job = dict(experiment=experiment, job_id=job_id, job_name=os.environ["SLURM_JOB_NAME"],
               array_job_id=None, cpu_per_task=int(os.environ["SLURM_CPUS_PER_TASK"]),
               python=sys.version, numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
               source_script_sha256=digest(Path(__file__)))
    completion = dict(engineering_verification="PENDING", baseline_reproduction="PENDING",
                      experiment_accounting="PENDING", prediction_verification="PENDING",
                      paired_comparison_verification="PENDING", configuration_reproducibility="PENDING",
                      protected_artifact_integrity="PENDING", cleanup_status="PENDING",
                      overall_execution_status="RUNNING", scheduler_postflight="PENDING")
    write_json(directory / "completion.json", completion)
    try:
        print("Job configuration", {**job, **vars(args)}, flush=True)
        require(args.n_subjects is None or args.mode == "single", "Participant limits are for single runs only")
        require(args.mode not in ("max", "aggregate") or args.source_job, "Specify the saved common job")
        data = Data(root)
        before = file_snapshot(data)
        specs = registry()
        study = Study(data, args, directory, job, specs)
        if args.mode in ("max", "aggregate"):
            study.current = args.common_experiment
        write_json(directory / "config.json", dict(**job, arguments=vars(args), data_sha256=data.identities,
                   target_columns=data.doc["target_columns"], nuisance_columns=data.nuisance_columns,
                   common_roster_sha256=roster_key(data.common), parcel_order=data.labels,
                   pca_components=PCA_COMPONENTS, ridge_alphas=RIDGE_ALPHAS, nuisance_alphas=NUISANCE_ALPHAS,
                   cohort_sizes=dict(development=len(data.ids), common=len(data.common), rgb_common=len(data.rgb),
                                     **{k: len(v) for k, v in data.available.items()})))
        table(directory / "feature_qc.tsv", data.feature_qc)
        table(directory / "common_cohort.tsv", [dict(participant_id=p, site=data.meta[p]["site"],
              outer_fold=data.outer_assignment[p], inner_validation_folds=json.dumps(data.inner_assignment[p]))
              for p in sorted(data.common)])
        synthetic_checks()
        completion["engineering_verification"] = "PASS"
        verify_history(data, specs, directory)
        completion["baseline_reproduction"] = "PASS"
        if args.mode == "single":
            key = next((s.id for s in specs.values() if args.input_type in (s.id, s.input_type)), None)
            require(key is not None, "Unknown --input-type")
            eligible = data.intersection(specs[key].blocks)
            require(args.cohort in (COHORT, "maxavail"), "Use common_390 or maxavail")
            participants = (data.common & eligible) if args.cohort == COHORT else eligible
            cohort = COHORT if participants == data.common else f"{args.cohort}_{len(participants)}"
            if args.n_subjects is not None:
                require(1 <= args.n_subjects <= len(participants), "Invalid --n-subjects")
                participants = set(sorted(participants)[:args.n_subjects])
                cohort = f"limit_{len(participants)}"
            study.evaluate(args.target, key, cohort, participants)
        else:
            study.run_common()
            if args.mode != "common":
                study.run_max()
            study.run_joint()
        complete = args.mode in ("full", "max", "aggregate")
        study.summarize(complete)
        completion.update(experiment_accounting="PASS", prediction_verification="PASS",
                          paired_comparison_verification="PASS",
                          configuration_reproducibility="PASS" if complete else "NOT_PERFORMED",
                          completed_configurations=len(study.predictions), failed_configurations=len(study.failures),
                          skipped_configurations=sum(r["status"] == "SKIPPED" for r in study.entries.values()),
                          saved_predictions=sum(len(v) for v in study.predictions.values()),
                          configurations_by_target=dict(Counter(k[0] for k in study.predictions)))
        verify_protected(data, before, directory)
        completion["protected_artifact_integrity"] = "PASS"
        matplotlib_cache = directory / ".matplotlib"
        if matplotlib_cache.is_dir():
            shutil.rmtree(matplotlib_cache)
        completion["cleanup_status"] = "PASS"
        completion["overall_execution_status"] = "COMPLETE"
        if (directory / "report.md").is_file():
            completion["report_sha256"] = digest(directory / "report.md")
        print("Completed", completion, flush=True)
    except Exception as error:
        completion.update(overall_execution_status="FAIL", error=str(error))
        traceback.print_exc()
        raise
    finally:
        for key, value in list(completion.items()):
            if value == "PENDING" and key != "scheduler_postflight":
                completion[key] = "NOT_PERFORMED"
        write_json(directory / "completion.json", completion)


if __name__ == "__main__":
    main()

# ROOT=/scratch/taosif/HBN_FMRI
# WRAPPER="$ROOT/models/emotion_aware_regression/validation/slurms/emotion_regression.slurm"
# EXP=emotion_benchmark_common_v01
# MAX=emotion_benchmark_maxavail_v01
#
# Single matched configuration
# sbatch --export=ALL,ROOT="$ROOT",EXPERIMENT_NAME="$EXP" "$WRAPPER" --mode single --target externalizing --input-type E9_movie_psc_sd_positive_negative --cohort common_390
#
# Complete investigation in one allocation, including bounded maximum availability and verification
# sbatch --export=ALL,ROOT="$ROOT",EXPERIMENT_NAME="$EXP",MAX_EXPERIMENT_NAME="$MAX" "$WRAPPER" --mode full
#
# Common cohort only
# COMMON_JOB=$(sbatch --parsable --export=ALL,ROOT="$ROOT",EXPERIMENT_NAME="$EXP" "$WRAPPER" --mode common)
#
# Bounded maximum availability using a completed common run
# MAX_JOB=$(sbatch --parsable --export=ALL,ROOT="$ROOT",EXPERIMENT_NAME="$MAX",COMMON_EXPERIMENT_NAME="$EXP" "$WRAPPER" --mode max --source-job "$COMMON_JOB")
#
# Consolidation and verification using a completed full run or completed common and maximum jobs
# sbatch --export=ALL,ROOT="$ROOT",EXPERIMENT_NAME="$EXP",MAX_EXPERIMENT_NAME="$MAX" "$WRAPPER" --mode aggregate --source-job "$COMMON_JOB" --source-job "$MAX_JOB"
#
# Resume missing or failed configurations from the numeric job identity of a prior full run
# sbatch --export=ALL,ROOT="$ROOT",EXPERIMENT_NAME="$EXP",MAX_EXPERIMENT_NAME="$MAX" "$WRAPPER" --mode full --source-job "$PRIOR_JOB"
#
# Record terminal allocation without another Slurm job. Include every prior attempt with --source-job.
# ROOT="$ROOT" EXPERIMENT_NAME="$EXP" "$ROOT/fmri_env/bin/python" -B "$ROOT/models/emotion_aware_regression/validation/scripts/emotion_regression.py" --mode receipt --receipt-job "$COMPLETED_JOB"

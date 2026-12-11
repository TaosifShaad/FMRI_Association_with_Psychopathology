"""Prepare development-only MovieTP admission, projected folds and Harvard–Oxford atlas."""

import argparse
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

DIMS = (91, 109, 91)
ADMITTED = "ADMIT_NOMINAL_ZERO_SHIFT"


def digest(path):
    with path.open("rb") as stream:
        return sha256_file(stream)


def sha256_file(stream):
    checksum = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(block)
    return checksum.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def recorded_path(value, project_root, original_root):
    """Resolve paths in frozen receipts after explicitly rebasing an original root."""
    path = Path(value)
    if path.is_absolute() and original_root is not None and path.is_relative_to(original_root):
        path = path.relative_to(original_root)
    return project_root / path


def eligible_timing(receipt, movie, site, affine, project_root, original_root=None):
    """Apply the original nominal-zero-shift admission to one development run."""
    events = recorded_path(receipt["raw_event_path"], project_root, original_root)
    sidecar = recorded_path(receipt["raw_json_path"], project_root, original_root)
    require(digest(events) == receipt["event_sha256"] and digest(sidecar) == receipt["raw_json_sha256"],
            "Frozen raw timing evidence changed")
    require(movie == recorded_path(receipt["derivative_bold"], project_root, original_root)
            and movie.is_file(), "Movie input mismatch")
    entity = movie.name.split("_task-")[1].split("_space-")[0]
    raw_entity = events.name.split("_task-")[1].removesuffix("_events.tsv")
    raw_site = events.parent.parent.name.removeprefix("ses-")
    require((entity, raw_entity, raw_site) ==
            (receipt["derivative_entity"], receipt["raw_entity"], receipt["site"]),
            "Acquisition metadata changed")
    if entity != raw_entity:
        return "QUARANTINE_RAW_DERIVATIVE_ACQUISITION_LABEL_DIFFERENCE"
    if raw_site not in {"HBNsiteRU", "HBNsiteCBIC"}:
        return "QUARANTINE_UNRESOLVED_SITE_TIMING"
    fields = receipt["frame_metadata"]
    if (not receipt["nominal_metadata_matches"] or raw_site != site
            or any(fields.get(key) not in (0, None)
                   for key in ("DelayTime", "NumberOfVolumesDiscardedByUser", "VolumeTiming"))):
        return "INSUFFICIENT_OR_CONFLICTING_METADATA"
    image = nib.load(movie)
    if image.shape != (*DIMS, 250) or not np.isclose(image.header.get_zooms()[3], .8, atol=1e-6):
        return "DERIVATIVE_HEADER_FRAME_CLOCK_MISMATCH"
    if not np.array_equal(image.affine, affine):
        return "FROZEN_MNI_GEOMETRY_MISMATCH"
    return ADMITTED


def build_atlas(config, atlas_root):
    """Build the ordered 63 Harvard–Oxford parcel masks on the frozen lattice."""
    affine = np.asarray(config["affine"])
    masks, labels, inputs = [], [], {}
    for recorded, checksum in config["atlas_inputs"].items():
        name = Path(recorded).name
        require(name not in inputs, "Duplicate atlas filename")
        inputs[name] = atlas_root / name
        require(digest(inputs[name]) == checksum, f"Atlas identity changed: {name}")
    for stem, region in (("cort", "Cortical"), ("sub", "Subcortical")):
        source = nib.load(inputs[f"HarvardOxford-{stem}-maxprob-thr25-2mm.nii.gz"])
        transform = (np.linalg.inv(source.affine) @ affine)[:3]
        require(np.allclose(source.header.get_zooms(), 2)
                and np.allclose(transform, np.round(transform), atol=1e-6), "Atlas lattice mismatch")
        mapped = np.asarray(resample_from_to(source, (DIMS, affine), order=0).dataobj).ravel()
        for label in ElementTree.parse(inputs[f"HarvardOxford-{region}.xml"]).findall(".//label"):
            name = label.text.strip()
            if stem == "sub" and any(term in name.lower()
                                     for term in ("white matter", "cerebral cortex", "ventricle")):
                continue
            mask = mapped == int(label.attrib["index"]) + 1
            require(mask.sum() >= 10, "Unexpected atlas parcel support")
            masks.append(mask)
            labels.append(name)
    require(labels == config["atlas_labels"] and len(labels) == 63, "Frozen parcel order changed")
    return np.stack(masks)


def project_folds(folds, development, admitted):
    """Restrict the original ordered nested folds to admitted development IDs."""
    def partition(fold, expected):
        train, valid = fold["train"], fold["valid"]
        train_ids, valid_ids = set(train), set(valid)
        require(len(train) == len(train_ids) and len(valid) == len(valid_ids)
                and not train_ids & valid_ids and train_ids | valid_ids == expected,
                "Frozen fold partition mismatch")
        return {"train": [pid for pid in train if pid in admitted],
                "valid": [pid for pid in valid if pid in admitted]}

    require(len(folds) == 5, "Expected five outer folds")
    output = []
    for outer in folds:
        projected = partition(outer, development)
        require(len(outer["inner"]) == 4, "Expected four inner folds")
        projected["inner"] = [partition(inner, set(outer["train"])) for inner in outer["inner"]]
        output.append(projected)
    return output


def prepare_development(config, split, accepted, stage2_rows, project_root, mask_root,
                        original_root=None):
    """Return development admissions after verifying local timing and accepted masks."""
    development = {row["id"]: row["site"] for row in split["development"]}
    timing = config["timing"]["participants"]
    require(len(development) == len(split["development"]) == 488
            and set(development) <= accepted.keys() <= stage2_rows.keys()
            and accepted.keys() == timing.keys() and len(accepted) == 627
            and len(stage2_rows) == 629, "Frozen cohort inputs disagree")
    subjects = {}
    for pid, site in sorted(development.items()):
        require(Path(pid).name == pid and pid not in {"", ".", ".."}, "Invalid participant ID")
        prior = timing[pid]
        movie = recorded_path(stage2_rows[pid]["movie_bold_path"], project_root, original_root)
        decision = eligible_timing(prior, movie, site, config["affine"], project_root, original_root)
        require(decision == prior["decision"], "Frozen development timing result changed")
        eligible = decision == ADMITTED
        mask = mask_root / pid / "shared_mask.nii.gz"
        checksum = accepted[pid]["hashes"]["shared_mask.nii.gz"]
        if eligible:
            require(digest(mask) == checksum, "Accepted shared-mask identity changed")
            image = nib.load(mask)
            require(image.shape == DIMS and np.array_equal(image.affine, config["affine"]),
                    "Accepted shared-mask geometry changed")
        subjects[pid] = {
            "group": "development", "site": site, "eligible": eligible, "reason": decision,
            "zero_shift": 0 if eligible else None, "movie_retained": prior["expected_retained"],
            "event_sha256": prior["event_sha256"], "sidecar_sha256": prior["raw_json_sha256"],
            "shared_mask_sha256": checksum,
        }
    admitted = [pid for pid, row in subjects.items() if row["eligible"]]
    require(Counter(development[pid] for pid in admitted) == {"HBNsiteRU": 266, "HBNsiteCBIC": 183},
            "Frozen development admission counts changed")
    return subjects, admitted, project_folds(split["folds"], set(development), set(admitted))


def verify_reference_folds(folds, reference):
    """Check projected membership against the original ISC fold-role assignments."""
    def check(name, fold):
        roles = reference["evaluations"][name]["roles"]
        expected = {pid: "train" for pid in fold["train"]}
        expected.update({pid: "validation" for pid in fold["valid"]})
        require(roles == expected, f"Original ISC fold membership differs: {name}")

    for number, fold in enumerate(folds, 1):
        outer = f"outer_{number}"
        check(outer, fold)
        for inner_number, inner in enumerate(fold["inner"], 1):
            check(f"{outer}_inner_{inner_number}", inner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "split", "accepted-plan", "stage2-manifest", "project-root",
                   "mask-root", "atlas-root", "output-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--original-root", type=Path)
    parser.add_argument("--reference-plan", type=Path,
                        help="Optional original ISC plan for admission and atlas identity checks")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    input_hashes = {key: digest(path) for key, path in {
        "config": args.config, "split": args.split, "accepted": args.accepted_plan,
        "stage2_manifest": args.stage2_manifest,
    }.items()}
    for key in ("split", "accepted", "stage2_manifest"):
        require(input_hashes[key] == config[f"{key}_sha256"], f"Frozen {key} identity changed")
    split = json.loads(args.split.read_text())
    accepted_rows = json.loads(args.accepted_plan.read_text())["plan"]["cohort"]
    with args.stage2_manifest.open(newline="") as stream:
        stage2_rows = list(csv.DictReader(stream))
    subjects, roster, folds = prepare_development(
        config, split, {row["participant_id"]: row for row in accepted_rows},
        {row["participant_id"]: row for row in stage2_rows}, args.project_root.resolve(),
        args.mask_root.resolve(), args.original_root,
    )
    atlas = build_atlas(config, args.atlas_root)
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    reference = json.loads(args.reference_plan.read_text()) if args.reference_plan else None
    with TemporaryDirectory(prefix=".cohort_", dir=output.parent) as temporary:
        staged = Path(temporary) / "cohort"
        staged.mkdir()
        atlas_path = staged / "atlas.npy"
        np.save(atlas_path, atlas, allow_pickle=False)
        atlas_hash = digest(atlas_path)
        if reference is not None:
            reference_roster = sorted(pid for pid, row in reference["subjects"].items()
                                      if row["group"] == "development" and row["eligible"])
            require(roster == reference_roster and atlas_hash == reference["atlas_sha256"]
                    and reference.get("split_sha256") == input_hashes["split"],
                    "Original ISC development roster, atlas or split identity differs")
            verify_reference_folds(folds, reference)
        plan = {
            "subjects": subjects, "development": roster, "folds": folds, "input_sha256": input_hashes,
            "split_sha256": input_hashes["split"],
            "roster_sha256": sha256(("\n".join(roster) + "\n").encode()).hexdigest(),
            "atlas_sha256": atlas_hash, "atlas_labels": config["atlas_labels"],
            "atlas_inputs": config["atlas_inputs"], "affine": config["affine"],
            "reference_plan_sha256": digest(args.reference_plan) if reference is not None else None,
        }
        (staged / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
        staged.rename(output)


if __name__ == "__main__":
    main()

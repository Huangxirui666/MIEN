#!/usr/bin/env python3
"""Verify MIEN release integrity, reproducibility, and package hygiene."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import py_compile
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mien  # noqa: E402
from mien.checkpoint import load_checkpoint  # noqa: E402
from mien.inference import rank_candidate_indices, run_inference  # noqa: E402
from mien.runtime import resolve_device  # noqa: E402


EXPECTED_VERSION = "1.0.0"
EXAMPLE_EVENT = "E1d150771256364178a9f"
EXPECTED_ARCHITECTURE = {
    "objective": "rank",
    "n_protein_feats": 17,
    "n_ligand_feats": 40,
    "edge_dim": 33,
    "hidden_dim": 128,
    "num_layers": 3,
    "dropout": 0.2,
    "hierarchical": True,
    "use_edge_attention": False,
    "use_coord_update": True,
    "use_torsion_features": True,
    "use_contact_geometry": True,
    "pocket_layers": 2,
    "directional_pocket": True,
}


class AuditFailure(RuntimeError):
    """Raised when a release invariant is not satisfied."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditFailure(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_checkpoints() -> str:
    manifest = json.loads((ROOT / "checkpoints" / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest["checkpoints"]
    _require(len(entries) == 3, "checkpoint manifest must contain three seeds")
    _require(manifest["architecture"] == EXPECTED_ARCHITECTURE, "manifest architecture mismatch")
    configs: list[dict[str, Any]] = []
    seeds: list[int] = []
    for entry in entries:
        checkpoint_path = ROOT / "checkpoints" / entry["checkpoint"]
        history_path = ROOT / "checkpoints" / entry["history"]
        _require(checkpoint_path.is_file(), f"missing checkpoint: {checkpoint_path.name}")
        _require(history_path.is_file(), f"missing history: {history_path.name}")
        _require(_sha256(checkpoint_path) == entry["sha256"], f"hash mismatch: {checkpoint_path.name}")
        _require(_sha256(history_path) == entry["history_sha256"], f"history hash mismatch: {history_path.name}")
        payload = torch.load(checkpoint_path, map_location="cpu")
        _require("state_dict" in payload and "model_config" in payload, "invalid checkpoint payload")
        _require(len(payload["state_dict"]) == 133, "checkpoint tensor count mismatch")
        _require(len(payload["state_dict"]) == int(entry["state_dict_tensors"]), "manifest tensor count mismatch")
        model, metadata = load_checkpoint(None, checkpoint_path, map_location="cpu")
        _require(model.config == EXPECTED_ARCHITECTURE, "loaded model architecture mismatch")
        _require(int(metadata["seed"]) == int(entry["seed"]), "checkpoint seed mismatch")
        _require(int(metadata["best_epoch"]) == int(entry["best_epoch"]), "checkpoint best-epoch mismatch")
        _require(math.isclose(float(metadata["best_score"]), float(entry["best_selection_score"]), abs_tol=1e-12), "checkpoint score mismatch")
        encoded = json.dumps(metadata, sort_keys=True)
        for fragment in ("/" + "home" + "/", "/" + "media" + "/", "smo" + "ke", "pil" + "ot"):
            _require(fragment.lower() not in encoded.lower(), "checkpoint metadata contains a non-portable term")
        configs.append(model.config)
        seeds.append(int(entry["seed"]))
    _require(seeds == [42, 43, 44], "unexpected seed order")
    _require(all(config == configs[0] for config in configs), "checkpoint architectures differ")
    return "3 checkpoints load strictly with 133 tensors each and matching hashes"


def _check_syntax_and_import() -> str:
    _require(mien.__version__ == EXPECTED_VERSION, "package version mismatch")
    source_files = sorted((SRC / "mien").glob("*.py"))
    _require(len(source_files) >= 20, "source package is incomplete")
    with tempfile.TemporaryDirectory() as temporary:
        temporary_path = Path(temporary)
        for index, source_file in enumerate(source_files):
            py_compile.compile(
                str(source_file),
                cfile=str(temporary_path / f"module_{index}.pyc"),
                doraise=True,
            )
    return f"package imports successfully and {len(source_files)} source files compile"


def _check_example_inference() -> str:
    checkpoint_paths = [ROOT / "checkpoints" / f"seed{seed}.ckpt" for seed in (42, 43, 44)]
    example = ROOT / "examples" / "6F8N"
    expected = pd.read_csv(example / "expected_ranking.csv")
    archive = pd.read_csv(ROOT / "data" / "benchmark" / "poses.csv")
    archive = archive[
        (archive["event_id"].astype(str) == EXAMPLE_EVENT)
        & (archive["engine"].astype(str) == "vinacarb")
    ].copy()
    _require(len(archive) == 20, "archived 6F8N Vina-Carb pool must contain 20 candidates")

    with tempfile.TemporaryDirectory() as temporary:
        output_csv = Path(temporary) / "ranking.csv"
        rows = run_inference(
            checkpoints=checkpoint_paths,
            reference_complex=example / "reference_complex.pdb",
            receptor=example / "receptor.pdb",
            reference_glycan=example / "reference_glycan.pdb",
            candidates=[example / "candidates"],
            out_csv=output_csv,
            event_id=EXAMPLE_EVENT,
            device="cpu",
            batch_size=20,
        )
        _require(len(rows) == 20, "6F8N inference did not return 20 candidates")
        observed = pd.read_csv(output_csv)

    _require(expected["candidate_id"].tolist() == observed["candidate_id"].tolist(), "example ranking order changed")
    expected_by_id = expected.set_index("candidate_id")
    observed_by_id = observed.set_index("candidate_id")
    observed_by_id = observed_by_id.loc[expected_by_id.index]
    for column in ("mien_score", "score_seed42", "score_seed43", "score_seed44"):
        difference = np.abs(
            pd.to_numeric(expected_by_id[column]).to_numpy()
            - pd.to_numeric(observed_by_id[column]).to_numpy()
        )
        _require(float(difference.max()) <= 1e-5, f"example score drift in {column}")

    ensemble = observed[["score_seed42", "score_seed43", "score_seed44"]].mean(axis=1)
    _require(
        float(np.abs(ensemble - observed["mien_score"]).max()) <= 1e-10,
        "observed ensemble is not the unweighted mean of seed scores",
    )
    archived_mean = archive[["mien_seed42_quality", "mien_seed43_quality", "mien_seed44_quality"]].mean(axis=1)
    _require(
        float(np.abs(archived_mean - archive["mien_ensemble_quality"]).max()) <= 1e-9,
        "archived ensemble is not the unweighted mean of seed scores",
    )

    source_suffix = observed_by_id.index.to_series().str.extract(r"(\d+)$")[0].to_numpy()
    observed_by_id["source_candidate_id"] = EXAMPLE_EVENT + "__" + source_suffix
    archive_for_merge = archive.rename(columns={"candidate_id": "source_candidate_id"})
    merged = observed_by_id.reset_index().merge(
        archive_for_merge,
        on="source_candidate_id",
        suffixes=("_release", "_archive"),
        validate="one_to_one",
    )
    _require(len(merged) == 20, "failed to match released and archived candidate identifiers")
    pairs = (
        ("score_seed42", "mien_seed42_quality"),
        ("score_seed43", "mien_seed43_quality"),
        ("score_seed44", "mien_seed44_quality"),
        ("mien_score", "mien_ensemble_quality"),
    )
    for release_column, archive_column in pairs:
        maximum = float(np.abs(merged[release_column] - merged[archive_column]).max())
        _require(maximum <= 1e-5, f"released inference differs from archive for {release_column}: {maximum:g}")
    _require(observed.iloc[0]["candidate_id"] == "candidate_02", "expected Top-1 candidate changed")
    return "6F8N CPU inference reproduces archived seed and ensemble scores within PDB precision"


def _check_cpu_fallback() -> str:
    with patch.object(torch.cuda, "is_available", return_value=False):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            device = resolve_device("cuda")
    _require(device.type == "cpu", "CUDA-unavailable fallback did not select CPU")
    _require(
        any("cpu" in str(warning.message).lower() for warning in caught),
        "CUDA-unavailable fallback did not emit a warning",
    )
    return "explicit CUDA request falls back to CPU with a warning"


def _check_tie_ordering() -> str:
    candidate_ids = ["candidate_04", "candidate_02", "candidate_01", "candidate_03"]
    scores = np.asarray([1.0, 1.0, 1.0 - 2e-13, 0.5], dtype=np.float64)
    order = rank_candidate_indices(scores, EXAMPLE_EVENT, candidate_ids)
    reverse_order = rank_candidate_indices(
        scores[::-1], EXAMPLE_EVENT, candidate_ids[::-1]
    )
    _require(
        [candidate_ids[index] for index in order]
        == [candidate_ids[::-1][index] for index in reverse_order],
        "tie ordering depends on input candidate order",
    )
    _require(order[-1] == 3, "clearly lower score was placed outside the final position")
    repeated = rank_candidate_indices(scores, EXAMPLE_EVENT, candidate_ids)
    _require(order == repeated, "tie ordering is not deterministic")
    return "numerically tied scores use stable input-independent SHA-256 ordering"


def _check_splits_and_archives() -> str:
    splits = pd.read_csv(ROOT / "data" / "model_manifests" / "splits.csv")
    benchmark_splits = pd.read_csv(ROOT / "data" / "benchmark" / "splits.csv")
    _require(splits.equals(benchmark_splits), "benchmark and manifest split tables differ")
    counts = splits["split"].value_counts().to_dict()
    _require(counts == {"train": 6241, "val": 780, "test": 780}, "unexpected split counts")
    _require(splits["event_id"].nunique() == len(splits) == 7801, "event identifiers are not unique")
    for column in ("event_id", "entry_id", "homology_cluster"):
        maximum = int(splits.groupby(column)["split"].nunique().max())
        _require(maximum == 1, f"{column} crosses data splits")

    ranking = pd.read_csv(ROOT / "data" / "model_manifests" / "ranking_events.csv")
    validation = pd.read_csv(ROOT / "data" / "model_manifests" / "validation_events.csv")
    _require(
        set(ranking["split"].astype(str)) == {"train", "val"},
        "ranking manifest must cover train and validation",
    )
    _require(
        ranking["split"].value_counts().to_dict() == {"train": 6241, "val": 780},
        "ranking manifest split counts are incorrect",
    )
    _require(set(validation["split"].astype(str)) == {"val"}, "validation manifest is not val-only")
    ranking_train = ranking[ranking["split"].astype(str) == "train"]
    for column in ("event_id", "entry_id", "homology_cluster"):
        _require(
            not (set(ranking_train[column].astype(str)) & set(validation[column].astype(str))),
            f"training and validation manifests overlap on {column}",
        )

    poses = pd.read_csv(ROOT / "data" / "benchmark" / "poses.csv")
    test_ids = set(splits.loc[splits["split"] == "test", "event_id"].astype(str))
    _require(set(poses["event_id"].astype(str)) == test_ids, "pose table does not cover the complete test set")
    seed_columns = ["mien_seed42_quality", "mien_seed43_quality", "mien_seed44_quality"]
    _require(poses[seed_columns + ["mien_ensemble_quality"]].notna().all().all(), "non-finite model scores in pose table")
    difference = np.abs(poses[seed_columns].mean(axis=1) - poses["mien_ensemble_quality"])
    _require(float(difference.max()) <= 1e-9, "pose table ensemble is not the mean of three seeds")
    return "7,801 events have leakage-free splits and 30,901 archived candidates match the ensemble rule"


def _text_files() -> list[Path]:
    files: list[Path] = []
    for relative in ("src", "workflows"):
        directory = ROOT / relative
        if directory.exists():
            files.extend(
                path for path in directory.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix not in {".pyc", ".pyo"}
            )
    for relative in (
        "README.md",
        "data/README.md",
        "examples/6F8N/README.md",
        "pyproject.toml",
        "environment.yml",
        "requirements.txt",
        ".gitignore",
    ):
        path = ROOT / relative
        if path.is_file():
            files.append(path)
    for relative in ("data/model_manifests", "data/benchmark", "examples/6F8N"):
        directory = ROOT / relative
        files.extend(
            path for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in {".csv", ".json", ".md", ".pdb"}
        )
    return sorted(set(files))


def _forbidden_fragments() -> tuple[str, ...]:
    return (
        "/" + "home" + "/",
        "/" + "media" + "/",
        "MIEN" + "_R1",
        "MIEN" + "-R1",
        "pil" + "ot",
        "smo" + "ke",
    )


def _check_release_hygiene() -> str:
    fragments = _forbidden_fragments()
    text_files = _text_files()
    for path in text_files:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError as exc:
            raise AuditFailure(f"could not read release text file {path}: {exc}") from exc
        for fragment in fragments:
            _require(fragment.lower() not in text, f"forbidden term in {path.relative_to(ROOT)}")

    for path in sorted((ROOT / "checkpoints").glob("*.ckpt")):
        raw = path.read_bytes().lower()
        for fragment in fragments:
            _require(fragment.lower().encode("utf-8") not in raw, f"forbidden term in {path.relative_to(ROOT)}")

    partial_files = [path for path in ROOT.rglob("*.partial") if path.is_file()]
    _require(not partial_files, "partial output files remain in the release")
    _require((ROOT / "checkpoints" / "manifest.json").is_file(), "checkpoint manifest is missing")
    _require((ROOT / "data" / "model_manifests" / "splits.csv").is_file(), "split manifest is missing")
    return f"{len(text_files)} text/data files and 3 checkpoints contain no non-portable terms"


def _managed_files() -> list[Path]:
    files: list[Path] = []
    for relative in ("src", "checkpoints", "data", "examples", "workflows", "verification"):
        directory = ROOT / relative
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if not path.is_file():
                continue
            if any(p == '__pycache__' or p.endswith('.egg-info') for p in path.parts) or path.suffix in {".pyc", ".pyo", ".partial"}:
                continue
            if "output" in path.relative_to(directory).parts:
                continue
            if path.name == "CHECKSUMS.sha256":
                continue
            files.append(path)
    for relative in ("README.md", "pyproject.toml", "environment.yml", "requirements.txt", ".gitignore"):
        path = ROOT / relative
        if path.is_file():
            files.append(path)
    return sorted(set(files), key=lambda path: path.relative_to(ROOT).as_posix())


def _write_checksums() -> str:
    lines = [
        f"{_sha256(path)}  {path.relative_to(ROOT).as_posix()}\n"
        for path in _managed_files()
    ]
    (ROOT / "CHECKSUMS.sha256").write_text("".join(lines), encoding="utf-8")
    return f"wrote CHECKSUMS.sha256 for {len(lines)} files"


def _verify_checksums() -> str:
    checksum_path = ROOT / "CHECKSUMS.sha256"
    _require(checksum_path.is_file(), "CHECKSUMS.sha256 is missing; run with --write-checksums")
    recorded: dict[str, str] = {}
    for line_number, line in enumerate(checksum_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 1)
        _require(len(parts) == 2 and len(parts[0]) == 64, f"malformed checksum line {line_number}")
        recorded[parts[1].strip()] = parts[0].lower()
    managed = {path.relative_to(ROOT).as_posix(): path for path in _managed_files()}
    _require(set(recorded) == set(managed), "CHECKSUMS.sha256 does not match the managed release file set")
    for relative, expected_hash in recorded.items():
        actual_hash = _sha256(managed[relative])
        _require(actual_hash == expected_hash, f"checksum mismatch: {relative}")
    return f"all {len(recorded)} managed files match CHECKSUMS.sha256"


def _run_check(name: str, check: Callable[[], str]) -> int:
    try:
        detail = check()
    except Exception as exc:
        print(f"[FAIL] {name}: {exc}", file=sys.stderr)
        raise
    print(f"[PASS] {name}: {detail}")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-checksums",
        action="store_true",
        help="Regenerate CHECKSUMS.sha256 before verifying it.",
    )
    args = parser.parse_args(argv)

    checks: list[tuple[str, Callable[[], str]]] = [
        ("checkpoints", _check_checkpoints),
        ("package", _check_syntax_and_import),
        ("6F8N inference", _check_example_inference),
        ("CPU fallback", _check_cpu_fallback),
        ("tie ordering", _check_tie_ordering),
        ("splits and archives", _check_splits_and_archives),
        ("release hygiene", _check_release_hygiene),
    ]
    if args.write_checksums:
        checks.append(("checksums", _write_checksums))
    checks.append(("checksums", _verify_checksums))

    passed = 0
    for name, check in checks:
        passed += _run_check(name, check)
    print(f"Release audit passed: {passed} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

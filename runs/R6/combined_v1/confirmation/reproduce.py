"""Verify the archived network experiment or reproduce it in a fresh folder.

run.py supplies the worker and postprocess.py supplies aggregation.
Outputs are written to a new directory. No language-model API is used.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import hashlib
import importlib.util
import importlib.metadata
import io
import json
import shutil
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify():
    """Check every raw archive member and recompute all published contrasts."""
    manifest = read(HERE / "checksums.json")
    changed = []
    required = manifest["code_and_inputs_sha256"]
    for name, expected in required.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            changed.append(name)
    if changed:
        raise RuntimeError("Released source or input changed: " + ", ".join(changed))
    names, plans, paths, certificates, groups = [], [], [], [], []
    for relative, info in sorted(manifest["archives"].items()):
        archive_path = HERE / relative
        assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == info["sha256"], relative
        with zipfile.ZipFile(archive_path) as archive:
            members = [item.filename for item in archive.infolist()]
            names.extend(members)
            for name in members:
                expected = manifest["raw_members_sha256"][name]
                assert hashlib.sha256(archive.read(name)).hexdigest() == expected, name
            archive_groups = sorted({Path(name).parts[1] for name in members})
            groups.extend(archive_groups)
            plans.extend(row for group in archive_groups for row in json.loads(
                archive.read(f"groups/{group}/logical_plans.json")))
            paths.extend(row for group in archive_groups for row in json.loads(
                archive.read(f"groups/{group}/candidate_paths.json")))
            certificates.extend(item for group in archive_groups for item in json.loads(
                archive.read(f"groups/{group}/certificates.json")).values())
    assert len(names) == len(set(names))
    assert set(names) == set(manifest["raw_members_sha256"])
    assert len(groups) == len(set(groups)) == 8
    inventory = read(HERE / "inventory.json")
    assert len(inventory) == 96 and len(plans) == 384 and len(certificates) == 64
    post = load_module("network_release_postprocess", HERE / "postprocess.py")
    tables = post.compute(read(ROOT / "runs/R6/config.json")["experiment"], inventory, plans, paths)
    for name, rows in tables.items():
        text = io.StringIO(newline="")
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(text, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        recomputed = list(csv.DictReader(io.StringIO(text.getvalue())))
        with (HERE / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
            original = list(csv.DictReader(stream))
        assert recomputed == original, "Aggregation differs: " + name
    result = {"raw_files_verified": len(names), "groups": len(groups), "tasks": len(inventory),
              "logical_plans": len(plans), "certificates": len(certificates),
              "accepted_logical_plans": sum(row["accepted"] for row in plans),
              "accepted_certificates": sum(row["zero_eens_certified"] for row in certificates),
              "recomputed_tables_equal": len(tables), "api_calls": 0}
    print(json.dumps(result, indent=2))
    return result


def new_output(path):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError("Choose a new output directory: " + str(path))
    path.mkdir(parents=True)
    return path


def runtime_record(output, mode):
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "cvxpy", "ecos")}
    data = {"mode": mode, "python": sys.version, "packages": versions,
            "configuration": "runs/R6/config.json", "api_calls": 0}
    (output / "rerun_environment.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def extract(path):
    output = new_output(path)
    for relative in read(HERE / "checksums.json")["archives"]:
        with zipfile.ZipFile(HERE / relative) as archive:
            for item in archive.infolist():
                target = (output / item.filename).resolve()
                if not target.is_relative_to(output):
                    raise ValueError("Unsafe archive path")
            archive.extractall(output)
    for name in ("inventory.json",):
        shutil.copyfile(HERE / name, output / name)
    post = load_module("network_release_postprocess", HERE / "postprocess.py")
    post.aggregate(output, read(ROOT / "runs/R6/config.json")["experiment"])


def smoke(path):
    output = new_output(path)
    runtime_record(output, "single_certificate_smoke")
    import engine
    profile = read(ROOT / "runs/R6/confirmation/profiles.json")[0]
    scene = next(s for s in read(ROOT / "shared/scenes.json") if s["id"] == "normal")
    config = read(ROOT / "runs/R6/config.json")["experiment"]["config"]
    run = load_module("network_experiment_worker", HERE / "run.py")
    result = engine.solve(profile, [scene], 0.5, "full_reveal", config, True, "release_smoke")
    run.save(output / "result.json", result)
    print(json.dumps({"profile": profile["id"], "scene": "normal", "initial_mwh": 0.5,
                      "certificate_only": True, "accepted": result["accepted"],
                      "failure_stage": result["acceptance"]["failure_stage"], "api_calls": 0}))


def group_worker(profile, energy, output, semantic_cache=None):
    run = load_module("network_experiment_worker", HERE / "run.py")
    run.HERE = Path(output)
    if semantic_cache is not None:
        run.SEMANTIC_CACHE = Path(semantic_cache)
    try:
        return run.worker(profile, energy)
    except Exception as error:
        return run.record_group_exception(profile, energy, repr(error))


def execute(path, jobs, semantic_cache=None):
    if semantic_cache is not None:
        semantic_cache = Path(semantic_cache).resolve()
        run = load_module("network_experiment_worker", HERE / "run.py")
        run.SEMANTIC_CACHE = semantic_cache
        run.inputs()  # Validate custom interpretations before creating output or starting workers.
    output = new_output(path)
    if semantic_cache is not None:
        shutil.copyfile(semantic_cache, output / "semantic_cache.json")
        semantic_cache = str(output / "semantic_cache.json")
    runtime_record(output, "full_confirmation_rerun")
    protocol = read(ROOT / "runs/R6/config.json")["experiment"]
    profiles = read(ROOT / "runs/R6/confirmation/profiles.json")
    for name in ("inventory.json",):
        shutil.copyfile(HERE / name, output / name)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(group_worker, profile, energy, str(output), semantic_cache)
                   for profile in profiles for energy in protocol["initial_mwh"]]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)
    post = load_module("network_release_postprocess", HERE / "postprocess.py")
    post.aggregate(output, protocol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Verify raw hashes and recompute tables without a solver")
    mode.add_argument("--extract", action="store_true", help="Extract all raw results and rebuild summary files")
    mode.add_argument("--smoke", action="store_true", help="Solve one normal-scene certificate")
    mode.add_argument("--execute", action="store_true", help="Rerun all 96 tasks; potentially slow")
    parser.add_argument("--output", type=Path, help="Fresh output directory; existing directories are refused")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--semantic-cache", type=Path, help="Custom LLM interpretations for --execute")
    args = parser.parse_args()
    if args.semantic_cache is not None and not args.execute:
        parser.error("--semantic-cache requires --execute")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.extract:
        extract(args.output or ROOT / "outputs/network-archive")
    elif args.smoke:
        smoke(args.output or ROOT / "outputs/network-smoke")
    elif args.execute:
        execute(args.output or ROOT / "outputs/network-rerun", args.jobs, args.semantic_cache)
    else:
        verify()

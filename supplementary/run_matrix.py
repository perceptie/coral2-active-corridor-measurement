"""Rebuild all three CPU experiments from an intact release, outside the checkout.

python supplementary/run_matrix.py --preflight
python supplementary/run_matrix.py --run ../coral-run --skylakex

The second command requires Linux and the indicated CPU support. Omit --skylakex
for native OpenBLAS selection. The default layout uses 56 allowed logical CPUs.
Durations belong to this run. No comparison to the release timings is made.
"""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BAY = Path("code/perception_clearing")
FLEET = Path("code/fleet_async")
STRESS = Path("code/compound_stress")
AUX = Path("results/supplementary")
DATA = Path("results/data")
PY = (sys.executable, "-sBu")
SYNC = "scale4 main asym blind scale3 scale2 scale1 scale0 large".split()
EXTRA = ("verify_numbers.py", "audit_diagnostics.py", "audit_pairs.py", "price_float32.json.gz")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n")


def verify_inputs():
    """Trust the release manifest, never copy a local cache or a previous run."""
    entries = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if (path.is_symlink() or path.resolve() != path or not path.is_relative_to(ROOT)
                or name in entries or sha(path) != digest):
            raise ValueError(f"Invalid release entry: {name}")
        entries[name] = digest
    for item in ("supplementary/run_matrix.py", "data/fleet_async_scaling.json", "requirements.txt",
                 *("supplementary/" + name for name in EXTRA)):
        if item not in entries:
            raise ValueError(f"Missing release entry: {item}")
    print(f"Release SHA-256 verified for {len(entries)} files", flush=True)
    return entries


def prepare(work, entries, args):
    for name, digest in entries.items():
        if name.startswith(("code/", "checkpoints/")) or name in (
                "data/fleet_async_scaling.json", "supplementary/run_matrix.py", "requirements.txt"):
            dst = work / name
        elif name in {"supplementary/" + k for k in EXTRA}:
            dst = work / AUX / Path(name).name
        else:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dst)
        assert sha(dst) == digest, name
    shutil.copyfile(ROOT / "SHA256SUMS", work / "SHA256SUMS")
    for d in ("logs", "cache", "tmp", DATA):
        (work / d).mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
               PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(work / "tmp"),
               XDG_CACHE_HOME=str(work / "cache"), TORCH_HOME=str(work / "cache"))
    env.pop("OPENBLAS_CORETYPE", None)
    if args.skylakex:
        env["OPENBLAS_CORETYPE"] = "SkylakeX"
    flags = ["-std=c++17", "-O3", "-fPIC", "-shared", "assignment.cpp", "-o", "libassign.so"]
    compiler = env.get("CXX", "c++")
    version = subprocess.check_output([compiler, "--version"], env=env, text=True).splitlines()[0]
    native = work / FLEET / "fleet_core"
    subprocess.run([compiler, *flags], cwd=native, env=env, check=True)
    write(work / "execution.json", dict(
        started=datetime.now(timezone.utc).isoformat(), release_manifest=sha(work / "SHA256SUMS"),
        platform=platform.platform(), machine=platform.machine(), python=sys.version,
        compiler=version, flags=flags, library=sha(native / "libassign.so"),
        openblas=env.get("OPENBLAS_CORETYPE", "native"), lanes=args.lanes,
        bay_workers=args.bay_workers, sync_workers=args.sync_workers,
        early_workers=args.early_workers, compound_workers=args.compound_workers))
    return env


def inputs(sample):
    """Run in a fresh interpreter with one thread per numerical library."""
    from importlib.metadata import version
    import check_inputs
    import archive
    import sync

    assert version("numpy") == "1.26.4" and version("torch").split("+")[0] == "2.6.0"
    assert version("pulp") == "3.3.2"
    archive.reference()
    archive.historical_comparison()
    archive.threshold_comparison([])
    weights = check_inputs.verify_weights()
    print("Verified", len(weights), "checkpoints and", len(check_inputs.SETTINGS), "settings")
    if sample:
        sync.init()
        from radio_audit import radio_episode
        sc, ep = sync.BSC[0], 8000000
        for row in (sync.pipeline(sc, ep, "PipeMatch"), radio_episode(sc, ep, "Balanced")):
            assert 0 <= row["retrieved"] <= row["arrived"] == 18 and row["decisions"] > 0
            print(row["method"], row["retrieved"], "retrievals,", row["decisions"], "decisions")


def single_inputs(workers, sample):
    import aggregate
    import metrology as m
    meta = aggregate.metadata(workers)
    assert len(m.jobs(m.SPLITS)) == 840
    print("Verified", len(meta["verified_upstream_sha256"]), "single-bay inputs")
    if sample:
        (m.OUT / "rows").mkdir()
        (m.OUT / "online").mkdir()
        (m.OUT / "probes").mkdir()
        job = ("held", 1900009, "V")
        print(m.do_job(("chain", 2600000, None)), m.do_job(job), m.diagnostic_job(job))


def second_lane(kind, workers):
    """Use the published job functions and record the actual compound worker count."""
    import multiprocessing as mp
    if kind == "metrology":
        import metrology as m
        (m.OUT / "probes").mkdir()
        jobs = [j for j in m.jobs(["cal", "held"]) if j[0] == "held" or j[2] in ("V", "B")]
        assert len(jobs) == 420
        fn = m.diagnostic_job
    else:
        import matrix as m
        assert kind == "compound" and workers in (8, 50)
        m.WORKERS = workers
        (m.ROOT / "rows").mkdir()
        m.write(m.ROOT / "runtime_design.json", m.manifest())
        jobs, fn = list(m.SEEDS), m.episode
        assert len(jobs) == 50
    with mp.get_context("fork").Pool(workers) as pool:
        for i, result in enumerate(pool.imap_unordered(fn, jobs), 1):
            if i % 5 == 0:
                print(i, len(jobs), result, flush=True)


def helper(expression):
    # All these subprocesses start in a code/<study>/ directory.
    return ("-c", "import sys; sys.path.insert(0, '../../supplementary'); "
            "import run_matrix as runner; runner." + expression)


def simulate(work, env, args):
    """Start three disjoint CPU lanes. The two radio pools share per-shard locks."""
    bay, sync, early = map(str, (args.bay_workers, args.sync_workers, args.early_workers))
    steps = {
        "early": [("early", FLEET, ("queue_radio.py", early))],
        "sync": [("sync", FLEET, ("sync.py", sync, *SYNC)),
                 ("radio", FLEET, ("queue_radio.py", sync))],
        "bay": [("episodes", BAY, ("evaluate.py", "--workers", bay, "chain", "raw", "held", "cal", "blind")),
                ("probes", BAY, helper(f"second_lane('metrology', {bay})")),
                ("compound", STRESS, helper(f"second_lane('compound', {args.compound_workers})"))]
    }
    running = {}
    try:
        while any(steps.values()) or running:
            for lane, todo in steps.items():
                if lane in running:
                    proc, name = running[lane]
                    if proc.poll() is None:
                        continue
                    del running[lane]
                    if proc.returncode:
                        raise RuntimeError(f"{name} exited {proc.returncode}. See logs/{name}.log")
                    print(datetime.now(timezone.utc).isoformat(), name, "finished", flush=True)
                if todo:
                    name, folder, task = todo.pop(0)
                    mask = ",".join(map(str, args.lanes[lane]))
                    cmd = ("nice", "-n", "10", "taskset", "-c", mask, *PY, *task)
                    print(datetime.now(timezone.utc).isoformat(), name, "CPUs", mask, flush=True)
                    with (work / "logs" / (name + ".log")).open("x") as log:
                        proc = subprocess.Popen(cmd, cwd=work / folder, env=env, stdout=log,
                                                stderr=subprocess.STDOUT, start_new_session=True)
                    running[lane] = proc, name
            if running:
                time.sleep(2)
    finally:
        for proc, _ in running.values():
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        for proc, _ in running.values():
            proc.wait()

    for folder, mask, expected in (
        (BAY, "rows/*.json", 840), (BAY, "online/*.json", 260), (BAY, "probes/*.json", 420),
        (FLEET, "shards/*.json", 700), (FLEET, "shards/*.npy", 700), (FLEET, "traces/*.npz", 150),
        (FLEET, "updates/*/*.json", 4000), (STRESS, "rows/*.json", 50)):
        assert len(list((work / folder).glob(mask))) == expected, (folder, mask)


def extract():
    """Project this run's raw measurements for the independent diagnostic checks."""
    import numpy as np

    def compressed(name, data):
        payload = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        with (ROOT / AUX / (name + ".json.gz")).open("xb") as f:
            with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as stream:
                stream.write(payload)

    base = ROOT / BAY
    calibration, online, evaluation, fixed, positions = [], [], [], [], []
    for p in sorted((base / "rows").glob("cal_*.json")):
        for r in read(p):
            prefix = [r["sensor"], r["seed"], r["regime"]]
            calibration.append(prefix + [r["method"], *r["anchor_delta_mm"]])
            if r["method"] == "full" and r["regime"] != "D":
                online.append(prefix + [r["trials"]])
    for p in sorted((base / "probes").glob("*.json")):
        for r in read(p):
            prefix = [r["sensor"], r["seed"], r["regime"]]
            if p.name.startswith("held_"):
                for k, v in r["data"].items():
                    evaluation.append(prefix + [k, v["depth_variance_mm2"], v["per_view_xy_mm"]])
            else:
                fields = ("view", "trials", "hits", "active", "active_hits")
                fixed.append(prefix + [[[t[k] for k in fields] for t in r["postlock"]]])
    compressed("registration_inputs", dict(calibration=sorted(calibration), online=sorted(online),
                                           evaluation=sorted(evaluation), fixed=sorted(fixed)))
    for p in sorted((base / "rows").glob("held_*_V.json")):
        for r in read(p):
            if r["method"] == "full" and r["protocol"] == "B":
                positions.append([r["seed"], r["sensor"], r["scene_sha256"], *r["anchor_delta_mm"],
                                  r["lock_view"], int(r["first_guarded"]), int(r["anchor_infeasible"]),
                                  r["first_closed"], r["clears"], "|".join(r["clear_reasons"]), r["status"]])
    assert len(positions) == len({(r[0], r[1]) for r in positions}) == 1400
    with (ROOT / AUX / "positions.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("seed sensor scene_sha256 dx_mm dy_mm lock_view first_guarded anchor_infeasible "
                         "first_closed clears clear_reasons status").split())
        writer.writerows(sorted(positions))

    calls = []
    for p in sorted((ROOT / FLEET / "shards").glob("scale*.json")):
        times = np.load(p.with_suffix(".npy"), allow_pickle=False)
        i = 0
        for r in read(p):
            end = i + r["decisions"]
            if r["method"] in ("PipeMatch", "CORAL-v1"):
                calls.append([f"{r['n']}x{r['m']}", r["method"], r["ep"], r["train_seed"],
                              times[i:end].tolist()])
            i = end
        assert i == len(times)
    assert len(calls) == 1500
    compressed("scheduler_calls", calls)


def run(work, args, sample):
    entries = verify_inputs()
    env = prepare(work, entries, args)

    def call(folder, *task):
        subprocess.run([*PY, *task], cwd=work / folder, env=env, check=True)

    call(BAY, *helper(f"single_inputs({args.bay_workers}, {sample})"))
    call(FLEET, *helper(f"inputs({sample})"))
    call(STRESS, "-c", "import matrix; assert len(matrix.manifest()['seeds']) == 50")
    if sample:
        print("Preflight passed. No full matrix or release-outcome comparison was run.")
        return

    simulate(work, env, args)
    call(BAY, "replay_check.py")
    for script in ("aggregate.py", "verify.py"):
        call(BAY, script, "--workers", str(args.bay_workers))
    call(FLEET, "design.py")
    call(FLEET, "design.py", "--check", "price.json")
    call(FLEET, "aggregate.py")
    call(FLEET, "verify.py")
    call(STRESS, "aggregate.py", "--workers", str(args.compound_workers))
    outputs = {
        "single_bay_metrology.json": BAY / "single_bay_metrology.json",
        "exact_trajectories.json": BAY / "exact_trajectories.json",
        "fleet_async_scaling.json": FLEET / "meas_m2_fleet_async.json",
        "compound_stress_3fleet.json": STRESS / "meas_m3_compound_stress.json",
    }
    compound = read(work / outputs["compound_stress_3fleet.json"])
    audit = compound["audit"]
    assert compound["design"]["nominal_reference"]["kind"] == "full_fleet"
    assert audit["nominal_v1_matches_m2"] == 300 and audit["rollouts"] == 1800
    assert audit["tests"] == 855 and audit["holm_families"] == 95
    for name, src in outputs.items():
        shutil.copyfile(work / src, work / DATA / name)
    call(AUX, "verify_numbers.py", "--write")
    call(AUX, "verify_numbers.py", "--check")
    call(BAY, *helper("extract()"))
    call(AUX, "audit_diagnostics.py")
    # audit_pairs also tests a specific historical float32 sensitivity sample.
    # It is preserved alongside that sample for a separate release comparison.
    results = work / "results"
    files = sorted(p for p in results.rglob("*") if p.is_file())
    (results / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(results)}\n" for p in files))
    write(work / "complete.json", dict(finished=datetime.now(timezone.utc).isoformat(),
          results_manifest=sha(results / "SHA256SUMS"), execution=sha(work / "execution.json")))
    print("Completed. Retained raw outputs in", work / "code", "and checked results in", results)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="temporary input checks and small CPU sample (default)")
    mode.add_argument("--run", type=Path, metavar="NEW_DIRECTORY", help="execute the entire matrix on Linux")
    parser.add_argument("--sync-workers", type=int, default=46, help="1..48, then reused for the radio queue")
    parser.add_argument("--early-workers", type=int, default=2, help="1..48 additional radio workers")
    parser.add_argument("--bay-workers", type=int, default=8, help="1..44 for single bays and probes")
    parser.add_argument("--compound-workers", type=int, choices=(8, 50), default=8,
                        help="compound pool shares the bay CPU allocation after metrology")
    parser.add_argument("--skylakex", action="store_true", help="request the reference OpenBLAS kernel on supported CPUs")
    args = parser.parse_args()
    if not (1 <= args.bay_workers <= 44 and 1 <= args.sync_workers <= 48 and 1 <= args.early_workers <= 48):
        parser.error("Worker count outside the simulator's supported range.")
    if args.skylakex:
        flags = {"avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl"}
        if (sys.platform != "linux" or platform.machine() != "x86_64"
                or not flags <= set(Path("/proc/cpuinfo").read_text().split())):
            parser.error("--skylakex needs Linux x86_64 with Skylake-X AVX-512 support.")
    args.lanes = {}
    if args.run is None:
        with tempfile.TemporaryDirectory(prefix="coral-preflight-") as tmp:
            run(Path(tmp), args, sample=True)
        return

    if sys.platform != "linux" or not all(shutil.which(k) for k in ("taskset", "nice")):
        parser.error("The complete run requires Linux with taskset and nice.")
    cpus = sorted(os.sched_getaffinity(0))
    count = args.sync_workers + args.early_workers + args.bay_workers
    if count > len(cpus):
        parser.error(f"Requested {count} CPUs, allowed {len(cpus)}. Reduce the worker counts.")
    for lane in ("sync", "early", "bay"):
        n = getattr(args, lane + "_workers")
        args.lanes[lane], cpus = cpus[:n], cpus[n:]
    work = args.run.expanduser().resolve()
    if work.is_relative_to(ROOT) or work.exists() or not work.parent.is_dir() or args.run.is_symlink():
        parser.error("Choose a new directory with an existing parent outside the release tree.")
    work.mkdir(mode=0o700)
    run(work, args, sample=False)


if __name__ == "__main__":
    main()

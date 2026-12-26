"""Optional non-destructive replay of the original concrete validation audit."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FILES = ("dedup_predictions.csv", "metrics.json", "predictions.csv")
THREAD_ENV = {"OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"1"}
HASH = re.compile(r"[0-9a-f]{64}\Z")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical_hashes(path: Path) -> dict[str, str]:
    """Read the existing published Linux reference digests, without rewriting them."""
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2 or not HASH.fullmatch(fields[0]):
            raise ValueError("Malformed historical reference digest")
        digest, filename = fields
        name = Path(filename).name
        if filename != f"results/{name}" or name not in FILES or name in result:
            raise ValueError("Unexpected or duplicate historical reference path")
        result[name] = digest
    if set(result) != set(FILES):
        raise ValueError("Missing historical reference digest")
    return result


def validate_output(output: Path, root: Path = ROOT) -> Path:
    """Keep generated predictions in a fresh ignored replay area or an external directory."""
    output = output.resolve()
    root = root.resolve()
    if output.is_relative_to(root) and not output.is_relative_to(root / "replay"):
        raise ValueError("Output must be outside the checkout or inside its ignored replay/ directory")
    if output == root / "replay" or output.exists():
        raise ValueError("Choose a new output directory; existing artifacts are not overwritten")
    return output


def compare_outputs(first: Path, second: Path, reference: dict[str, str]) -> dict:
    rows = []
    for name in FILES:
        a, b = sha(first / name), sha(second / name)
        # Direct byte comparison is also used, independently of the digest comparison.
        identical = (first / name).read_bytes() == (second / name).read_bytes()
        rows.append({
            "file": name,
            "first_sha256": a,
            "second_sha256": b,
            "historical_linux_sha256": reference[name],
            "local_runs_byte_identical": identical,
            "first_matches_historical_linux": a == reference[name],
        })
    return {
        "local_replay_exact": all(row["local_runs_byte_identical"] for row in rows),
        "historical_linux_reference_exact": all(row["first_matches_historical_linux"] for row in rows),
        "files": rows,
    }


def status_code(report: dict, require_linux_reference: bool) -> int:
    if not report["local_replay_exact"]:
        return 1
    if require_linux_reference and not report["historical_linux_reference_exact"]:
        return 2
    return 0


def execute(source: Path, output: Path, require_linux_reference: bool = False) -> int:
    source = source.resolve()
    if not source.is_file():
        raise ValueError("Source ZIP is missing; run python fetch.py first or supply --source")
    output = validate_output(output)
    reference = historical_hashes(ROOT / "REPLAY_HASHES.txt")
    output.mkdir(parents=True, exist_ok=False)
    first, second = output / "run1", output / "run2"
    env = {**os.environ, **THREAD_ENV}
    def run(script, directory):
        subprocess.run([sys.executable, str(ROOT/script), str(source), str(directory)],
                       cwd=ROOT, env=env, check=True)
    # The original scripts remain untouched. Audit the first generated run exactly
    # as the historical shell workflow does, then verify a second complete replay.
    run("study.py", first)
    run("audit.py", first)
    run("study.py", second)
    report = compare_outputs(first, second, reference)
    report.update({
        "original_source_sha256": sha(source),
        "original_audit_passed": True,
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "require_historical_linux_reference": require_linux_reference,
        "note": ("Local deterministic replay and historical Linux byte identity are separate checks. "
                 "A mismatch against historical Linux hashes does not establish numerical equivalence or a defect. "
                 "See MAC-VALIDATION.md for previously observed platform differences."),
    })
    (output / "verification.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    print("Independent audit: PASS")
    print("Two local runs byte-identical:", "YES" if report["local_replay_exact"] else "NO")
    print("Historical Linux reference byte match:", "YES" if report["historical_linux_reference_exact"] else "NO")
    print("Results retained in the selected fresh output directory.")
    return status_code(report, require_linux_reference)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"data"/"source.zip")
    parser.add_argument("--output", type=Path, default=ROOT/"replay"/"local",
                        help="New directory outside checkout or inside ignored replay/ (default replay/local)")
    parser.add_argument("--require-linux-reference", action="store_true",
                        help="Also require exact historical Linux byte hashes (exit 2 on mismatch)")
    args = parser.parse_args(argv)
    try:
        return execute(args.source, args.output, args.require_linux_reference)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Replay stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

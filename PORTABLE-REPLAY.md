# Portable, non-destructive replay (optional tooling addition)
The original frozen run.sh and historical hash manifests are preserved. That shell command regenerates files in the archived results/ directory and requires exact Linux-reference SHA-256 hashes with the platform's sha256sum utility. The existing Apple M1 report explicitly documents that locally repeated Mac outputs are byte-identical to each other but differ from historical Linux hashes. Local replay consistency, the original numeric audit and cross-platform binary identity are separate properties.

Use this optional Python wrapper to keep the archived results intact:
```sh
python fetch.py
python replay_portable.py --output replay/local
```
Run from the repository root (or pass absolute paths to the script and arguments). With pinned requirements installed, the wrapper invokes the original study.py and audit.py without altering their code, methods, folds, data or settings. It generates two complete runs into a fresh output directory, performs the original independent audit on the first, and compares the complete outputs byte-for-byte. It uses Python's standard-library digest rather than requiring sha256sum.

By default it also reports whether the generated files match the archived Linux reference digests. A locally reproducible audited result may not have historical Linux byte identity (see MAC-VALIDATION.md); mismatch is not evidence of equivalence or a defect. To explicitly require the original Linux hashes:
```sh
python replay_portable.py --output replay/linux-exact --require-linux-reference
```
Exit codes: 0 means original audit and local exact replay passed (and historical reference exact if requested); 1 means input/output or audit/replay failure; 2 means local replay passed but explicitly required historical Linux hashes differed. A new verification.json in the output directory records local and historical comparisons separately. No original result hashes are rewritten. The source archive remains exact and validated by the original study.

Output must be a new path outside the checkout or underneath its ignored replay/ directory. Existing paths and archived results/ cannot be used by this wrapper. Generated row-level predictions remain local; do not redistribute raw input or generated row-level data. Use a new output path each run. This addition is not part of the originally frozen source/checksum artifact and does not change any prior study finding. No construction design, engineering or safety guidance.

Tests: python -m unittest test_replay_portable -v (standard library only).

Verification on Linux (Python 3.12.16) and Apple M1 (Python 3.12.15): six wrapper tests and the original five-test audit passed; the three outputs matched byte-for-byte between the two local runs on each platform. Linux matched all three historical reference digests; Mac did not, consistent with the earlier Mac validation report. Archived metrics, shell runner and reference digests remained unchanged.

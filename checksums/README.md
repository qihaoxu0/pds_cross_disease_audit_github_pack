# Integrity checks

Run `python scripts/verify_release.py` from the repository root to verify the SHA-256 digests and the numerical checks. Alternatively, use `sha256sum -c checksums/SHA256SUMS.txt` where available.

The release manifest covers every non-README file below `data/` and `outputs/`. It does not cover scripts, citation metadata or documentation.

Maintainers should run `python checksums/generate_sha256.py` from the root only after reviewing intended changes. Regenerating the manifest before verification would hide unexpected changes.

# Publication tools

Use Python 3.11+ without optimization. Run these commands at the repository root.

- `python3 scripts/verify_params.py` checks finite Gram counts, v0.3 Rust+Lean parameters (`P60`/`ZETA16`, `B4` primes, 3-ring `S-1` bound `< 2^-179`, Whiteout/SHUTTLE/V4 profiles, `tau=18/19`), the finite byte sampler bound and gadget truth tables. It makes no hardness estimates.
- `python3 scripts/test_packaging.py` exercises the denylist, including strings spanning read boundaries, every escaped or hex-dumped spelling of each entry, oversized files, build trees, links, v0.3 strict zero-C++ / singleton checks, and invalid renames.
- `python3 scripts/test_proof_tampering.py` runs framing, 1-bit, multi-bit, and public-statement tamper gauntlets against a verifier command (or `--v03-self-test` against a live `SPLF60` receipt via `spliff-cli`).
- `python3 scripts/hygiene_audit.py` scans the entire checkout, including hidden and ignored files, path names, binary fixtures and the scanner itself. It exits 1 for private markers, unreadable entries, links, build directories, compiled artifacts and files larger than 5,000,000 bytes. The single 19-table fixture `srel/osaka_evm.srel` has a pinned size and SHA-256 digest and receives the same private-marker scan. A marker also counts when it is spelled with hex, octal or Unicode character escapes, percent or numeric character references, a separated or `0x` byte list, or a run of hex digits. Two short entries match only as whole words. Run it on a clean checkout. Do not publish build output.
- `python3 scripts/rename_project.py --name "Example" --slug "example"` updates the README title and checkout command in one atomic file replacement. These are the two project branding fields. It leaves the working directory name, Git remotes, scientific paper title, Lean namespace and wire identifiers unchanged.

The benchmark wrapper is used from a component directory. It serializes cooperating runs within one checkout using an advisory lock. It cannot guarantee an otherwise idle machine.

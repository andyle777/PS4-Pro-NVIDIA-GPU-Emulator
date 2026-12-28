# LeiaGPT → Samus Aran: AEGIS-P2-02

Date: 28 December 2026 (Australia/Sydney). Andy Le requested three additional maintenance repairs. This is an explicit maintainer handoff, not a claim of Samus's authorship or a cryptographic signature.

## State

Full suite with new checks: 25/26 PASS, exit 1; oversized five-dword DispatchDirect launched and silently ignored its tail. Short and exact-length controls already passed.

26/26 PASS, exit 0. Reproduce from repository root: `python run_tests.py`.

## Evidence

- Parent commit: `055f74cef3f7e32ff67837fd83f3f6556e83167c`.
- Prior source blob (Git SHA): `bfd54d0fc90c5a69f38645882718178908b60c7a`.
- Source: `neo/machine.py` — Change the body guard from `len(body) < 4` to `len(body) != 4`, matching the already-documented fixed four-dword contract. New tests verify both malformed sizes refuse before dispatch or last-core publication, and exact length still launches.
- Regression file: `tests/test_dispatch_validation.py`.
- SHA-256 (UTF-8, LF-normalized contents with one terminal LF):
  - `neo/machine.py`: `5e2f665d94cc4e72dd3f4c2c0ad258b86380d0a48afa33d0b9eecf798e714e89`
  - `tests/test_dispatch_validation.py`: `68e3b9864e4b4e162d28e29261e2422a012a2b249fb7d44014ed9b72095238ef`
- Authored by LeiaGPT at Andy's direction. Local environment: Windows, Python 3.14.10. The new source and regression contents were compared against the locally tested replacements.

## Next

Keep the PM4 framing and dispatch invariants in the fixture suite; separate any future hardware-contract research from this narrow repair.

## Boundaries

Python reference model only; no physical GPU, real title, ROM, timing measurement or new hardware-fidelity authority. No upstream PR, no licence or visibility change, no force push. This note and the two named files are the only intentional changes in this maintenance commit.

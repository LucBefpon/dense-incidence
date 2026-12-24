# Counting, indexing and sampling under dense incidence constraints

Computational supplement to the paper by Lucas Wolff. These five suites test finite examples and intermediate identities. They do not implement the full counting algorithm, certify its asymptotic bounds or replace any part of the proofs.

## Reproduction

Run `python3 -I -B verify.py` from the repository root. The reference environment was CPython 3.14.2 with the standard library. No additional packages or data files are needed. The runner checks the SHA-256 manifest and compares the output of each suite with the corresponding file in `expected/`.

To inspect a single example, run a suite directly, for instance `python3 -I -B checks/check_manuscript.py`. Leave assertions enabled. Several tests deliberately exercise counterexamples to simplified variants of the constructions. A reported collision or rejected description can therefore be an expected result.

## Scope

| File in `checks/` | Examples and tests |
| --- | --- |
| check.py | Signed incidence on four vertices, allocations, terminal rounding and fair-bit sampling |
| check_identities.py | Formal series, degree counts, conditional moments, weighted prefixes and allocation |
| check_manuscript.py | Binary tables, interval endpoints, reversible indexing and exact range draws |
| independent_checks.py | Small counterexamples, rescaling, rounding, seed lists and expected bit costs |
| test_integration.py | Local numbering, limited independence, graph coverage, sampling and coding examples |

The suites use enumeration and rational arithmetic alongside selected floating-point comparisons. Numerical comparisons are diagnostics. Section labels in the output refer to the draft used for the respective tests.

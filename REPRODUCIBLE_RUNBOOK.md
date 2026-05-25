# Reproducible Runbook

All commands are relative to the repository root.

## Environment

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The NumPy 1.x pin is intentional because this package treats pyCUFSM 0.1.7 as
the tested finite-strip engine.

## Basic checks

```bash
.venv\Scripts\python -m unittest discover -s tests -v
```

## Regenerate manuscript tables and figures from included derived data

```bash
.venv\Scripts\python scripts\t80_hi_atlas_statistics.py
.venv\Scripts\python scripts\t60_make_hi_submission_figures.py
.venv\Scripts\python scripts\t82_hi_representative_signature_cases.py
```

## Notes

- The included atlas is a derived finite-strip dataset.
- Shell-FE numerical-check summary tables are included, but third-party solver binaries and raw solver decks are excluded.
- The package is for elastic eigenvalue buckling evidence only and should not be used as a strength-capacity model.

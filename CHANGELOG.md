# Changelog

## [Unreleased]

### Added
- Browser workbench (`ui/server.py`, `ui/index.html`) that runs `DriftDetectorPipeline.run()` on a synthetic stream.

### Fixed
- The workbench timeline plots the measured rolling errors, and accepts streams at the minimum size.

## [0.2.0] - 2026-12-28

### Added
- PEP 621 `pyproject.toml` with single-line upper-bounded dependencies and committed `uv.lock`.
- Multi-job CI running Ruff lint/format, Mypy, Bandit SAST, `pip-audit`, and coverage gate across Python 3.11 & 3.12.
- Dependabot config, tag-triggered release workflow, `py.typed`, `.editorconfig`, `CONTRIBUTING.md`, and `SECURITY.md`.

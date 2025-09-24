# Contributing

Thanks for your interest in contributing!

## How to propose changes
1. Fork the repository and create a new branch:
   ```bash
   git checkout -b feat/<short-name>
   ```
2. Make your changes with clear commit messages.
3. Ensure:
   - No large artifacts (`*.pt`, `*.tar*`, big `*.zip`) are committed.
   - All scripts run with zipped HTML (see `datasets/README.md`).
   - New domains follow `benchmarks/swde/<domain>/` schema conventions.
4. Run linters/tests if available, and regenerate summaries if you changed results:
   ```bash
   python scripts/build_results_summary.py --method tgnn
   python scripts/compare_methods.py
   ```
5. Open a Pull Request with a concise description and rationale.

## Code style
- Python 3.9+, type hints encouraged.
- Keep `src/pipelines/` small and composable; heavy logic lives in `src/data/` or `src/models/`.
- Avoid duplicating domain logic; extend `src/domains/registry.py` instead.

## Reporting issues
Please include:
- OS + Python + library versions (`python scripts/check_env.py`)
- exact command(s) you ran
- minimal snippet / sample files to reproduce

## License
By contributing, you agree that your contributions will be licensed under the MIT License.

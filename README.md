# Lunar Habitat Testbed

An independent re-implementation and extension of

> A. Abedin and T. Jin, "A Multicriteria Reliability Design for Lunar Habitat Launch and Sustainment via On-Orbit Maintenance," *IEEE Transactions on Reliability*, vol. 75, 2026. [doi:10.1109/TR.2026.3722861](https://doi.org/10.1109/TR.2026.3722861)

The paper is not included in this repository. Please read it from the publisher.

**Website:** `site/final/` (a plain-language guide, our check and our extension, plus a teaching game).

## What is here

| Folder | What it is |
|---|---|
| `engine1/` | The paper's model in Python: reliability, both repair-shop queues, spare-part stock-out, availability and mass. |
| `verify/` | Scripts that recompute the paper's equations and table values. Inputs read from the paper are in `verify/data.py`; anything we had to assume is marked `ASSUMED`. |
| `des/claude/` | Our discrete-event simulator of a whole lunar base: every part ages, fails, is serviced, queues at a shop and returns. |
| `des/codex_habitat/` | A second simulator written independently from the same specification, for cross-checking. The two agree on 1,280 of 1,280 comparisons. |
| `experiments/` | Q1 (does a brand-new base change the best design?) and Q2 (should the first service of identical parts be staggered?), with SHA-256 provenance manifests. |
| `analysis/` | Probes and comparison reports. |
| `kaggle/` | Packs the code for cloud runs. The heavy runs were done on Kaggle. |
| `site/` | The website and its build script for static hosting. |

## Run

Python 3.12 with numpy and scipy (pytest for the tests). Run from the repository root:

```bash
PYTHONPATH=. python -m pytest engine1 experiments analysis des/claude des/test_compare.py -q
cd verify && python tier1_closed_form.py
PYTHONPATH=. python des/claude/run_habitat.py validate      # about 8 minutes
```

Result files are not included because of their size; they are available on request. Tests that need them are skipped.

## Notes

- This is independent work. It is not affiliated with or endorsed by the authors, IEEE or NASA.
- Some inputs are not printed in the paper and are reconstructed: the planned replacement ages, and the 5 habitats, which are inferred from the paper's Case 16. See the website's "Limits" page.
- Images in `site/final/img` are from the NASA Image and Video Library; credits are in `site/assets/CREDITS.md`.

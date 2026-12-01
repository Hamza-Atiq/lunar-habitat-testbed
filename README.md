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
| `des/codex_habitat/` | A second simulator written independently from the same specification, for cross-checking. `des/compare_habitat.py des/out_claude.json des/out_codex.json des/crosscheck_cases.json des/required_metric_paths.json` gives 1,280 PASS, 0 WARN, 0 FAIL, 0 missing (it fails on any missing case, horizon or metric, including a required case or metric missing from both outputs). |
| `experiments/` | Q1 (does a brand-new base change the best design?) and Q2 (should the first service of identical parts be staggered?), with SHA-256 provenance manifests. |
| `analysis/` | Probes and comparison reports. |
| `kaggle/` | Packs the code for cloud runs. The heavy runs were done on Kaggle. |
| `site/` | The website and its build script for static hosting. `site/final/*.html` are page bodies; `site/build_vercel.py` adds the doctype, `lang`, charset and viewport. |

## Run

Python 3.12 with numpy and scipy (pytest for the tests). Run from the repository root:

```bash
PYTHONPATH=. python -m pytest engine1 experiments analysis des/claude des/test_compare.py -q
(cd verify && python tier1_closed_form.py)                  # runs inside verify/, then returns
PYTHONPATH=. python des/claude/run_habitat.py validate      # about 8 minutes
```

Most result files are not included because of their size; they are available on request. Tests that need them are skipped.

Included: the Q2 headline summary `results/q2/q2_table_g9.json` (8 service policies × 4 horizons, 32,000 replays each: mean, standard error and 95% CI for uptime, worst-habitat uptime, any-outage share, planned and breakdown replacements, crew hours, queue peaks and mass) and its provenance manifest `results/manifest_q2_head2.json` (SHA-256 of the code, inputs and output). The table's intervals are mean ± 1.96 SE; for the yes/no outage share these are superseded by the exact (Clopper–Pearson) intervals in `results/q2/q2_table_g9_any_outage_exact_ci.json` (`analysis/q2_binomial_ci.py`), which do not collapse to zero width when every replay had an outage. Mass values in the table are a limited ledger of the terms that change between designs (spares, shop equipment and their launch, broken-part trips); they exclude fixed payload such as the habitats' life-support modules (15.9 t for five habitats) and the cargo vehicle's dry mass.

Seeds: every policy in an experiment uses the same base seed per replay (common seed streams). Because policies change the order of events, this does not match randomness event by event. Q1 stages reuse the stage-1 seeds, so the first 250 replays of a later stage repeat stage 1; final candidates should be confirmed with fresh seeds.

## Notes

- This is independent work. It is not affiliated with or endorsed by the authors, IEEE or NASA.
- Some inputs are not printed in the paper and are reconstructed: the planned replacement ages, and the 5 habitats, which are inferred from the paper's Case 16. See the website's "Limits" page.
- Images in `site/final/img`: the `ARC-*` and `iss*` files are from the NASA Image and Video Library; the `ai-*` files are AI concept illustrations made for this site. Credits are in `site/assets/CREDITS.md`.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The license does not cover the paper (not included), the NASA images (NASA media guidelines apply) or other third-party material.

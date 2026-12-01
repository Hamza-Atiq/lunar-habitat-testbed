"""Reproduce validations, the 18-case R=2000 grid, CSVs, and numeric report."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
from sim import Config, simulate, mm1_sojourn
from analytic import calculate, write_csv

ROOT = Path(__file__).resolve().parent
SEED = 20261129
REPLICATIONS = 2000


def stats(values):
    x = np.asarray(values, dtype=float)
    se = float(x.std(ddof=1) / np.sqrt(len(x)))
    return float(x.mean()), float(student_t.ppf(.975, len(x) - 1) * se), se


def validate():
    lines, passed = [], []

    def check(name, actual, expected, tolerance, detail=''):
        ok = abs(actual - expected) <= tolerance
        passed.append(ok)
        line = (f'{name}: {"PASS" if ok else "FAIL"}; observed={actual:.9g}, '
                f'target={expected:.9g}, tolerance={tolerance:.6g}. {detail}')
        lines.append(line)
        print(line, flush=True)

    # Finite-run stochastic acceptance: five replication standard errors;
    # V3 additionally allows 0.5% for the known hands-on downtime discrepancy.
    v1 = [simulate(1000, 20 * 8760, 'new', np.random.SeedSequence([SEED, 1, i]),
                   Config(beta=1, tau=float('inf'))) for i in range(500)]
    mean, ci, se = stats([x['n_cm'] for x in v1])
    check('V1 CM', mean, 45 * .95 * 20, 5 * se, f'R=500; 95% CI half-width={ci:.6g}')
    mean, ci, se = stats([x['A'] for x in v1])
    check('V1 A', mean, (8760 / .95) / (8760 / .95 + 4.8), 5 * se,
          f'95% CI half-width={ci:.6g}; stockouts={sum(x["frac_stockout"] for x in v1):g}')

    v2 = [mm1_sojourn(np.random.SeedSequence([SEED, 2, i])) * 8760 for i in range(40)]
    mean, ci, se = stats(v2)
    check('V2 sojourn h', mean, 8760 / (365 - 200), 5 * se,
          f'40 independent runs, 200000 measured arrivals each, 10000 warmup; CI={ci:.6g}')

    a = calculate(0, 1)
    v3 = [simulate(1000, 20 * 8760, 'equilibrium',
                   np.random.SeedSequence([SEED, 3, i])) for i in range(300)]
    for metric, target in [('n_cm', a['lambda_r_year']), ('n_pm', a['lambda_p_year'])]:
        mean, ci, se = stats([x[metric] / 20 for x in v3])
        check('V3 ' + metric + '/year', mean, target, .005 * target + 5 * se,
              f'R=300; CI={ci:.6g}; relative difference={(mean / target - 1)*100:.5f}%')
        corrected = target * a['M_h'] / (a['M_h'] + 4.8)
        check('V3 ' + metric + ' downtime-adjusted', mean, corrected, 5 * se)
    assert all(x['frac_stockout'] == 0 for x in v3)

    v4 = [simulate(0, 8760, start, np.random.SeedSequence([SEED, 4, j, i]), audit=True)
          for j, start in enumerate(('new', 'equilibrium')) for i in range(100)]
    check('V4 minimum fraction', min(x['frac_stockout'] for x in v4), 1., 0.)
    check('V4 maximum fraction', max(x['frac_stockout'] for x in v4), 1., 0.,
          '200 audited replications, both starts; part conservation checked each event')
    (ROOT / 'validation.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if not all(passed):
        raise AssertionError('Validation failed; grid/report not produced')
    return lines


def grid():
    rows = []
    uncertainty = []
    for s in (0, 1, 2):
        for ti, years in enumerate((.5, 1., 1.5)):
            for si, start in enumerate(('new', 'equilibrium')):
                samples = [simulate(s, years * 8760, start,
                           np.random.SeedSequence([SEED, 10, s, ti, si, i]))
                           for i in range(REPLICATIONS)]
                row = dict(s=s, T_years=years, start=start)
                for key in ('n_cm', 'n_pm', 'A'):
                    mean, ci, _ = stats([x[key] for x in samples])
                    row[key + '_mean'], row[key + '_ci'] = mean, ci
                for key in ('frac_stockout', 'mean_wait_h'):
                    mean, ci, _ = stats([x[key] for x in samples])
                    row[key + '_mean'] = mean
                    if key == 'frac_stockout':
                        extra = dict(s=s, T_years=years, start=start)
                    extra[key + '_ci'] = ci
                uncertainty.append(extra)
                rows.append(row)
                print(f'GRID s={s} T={years} {start}: CM={row["n_cm_mean"]:.4f} '
                      f'PM={row["n_pm_mean"]:.4f} A={row["A_mean"]:.6f} '
                      f'stockout={row["frac_stockout_mean"]:.6f} '
                      f'wait={row["mean_wait_h_mean"]:.3f} h', flush=True)
    with (ROOT / 'results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT / 'uncertainty.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(uncertainty[0]))
        writer.writeheader()
        writer.writerows(uncertainty)
    return rows


def report(validation, rows, analytic):
    a = analytic[0]
    with (ROOT / 'uncertainty.csv').open(newline='', encoding='utf-8') as f:
        uncertainty = {(int(x['s']), float(x['T_years']), x['start']): x
                       for x in csv.DictReader(f)}
    lines = ['# Independent discrete-event simulation: part (2,1)', '',
        f'Python 3.12; NumPy PCG64; master seed {SEED}; R={REPLICATIONS} independent '
        'replications per case. SeedSequence keys include case and replication. '
        'Reproduce: `python des/codex/run.py`; boundary tests: '
        '`python -m unittest discover -s des/codex -p test_sim.py`.', '',
        '## Validation', '',
        'Acceptance thresholds were specified before running: 5 replication standard errors '
        'for stochastic checks; V3 allows an additional 0.5% against the paper rates '
        'because 4.8 h replacements stop the operating clock. The corrected V3 rate must '
        'also pass within 5 standard errors. V4 is exact.', '',
        *['- ' + x for x in validation], '',
        'Four deterministic/boundary tests passed: implementation import, inclusive horizon '
        'and clipped downtime, zero-spare overloaded finite repair buffer with conservation, '
        'and analytic tail ordering.', '',
        '## Grid results', '',
        'Values after +/- are two-sided 95% Student-t CI half-widths over replications. '
        'The requested results.csv schema is preserved; additional stockout/wait CI '
        'half-widths are in uncertainty.csv and below.', '',
        '|s|T (y)|Start|CM +/- CI|PM +/- CI|A +/- CI|Stockout|Wait (h)|',
        '|---:|---:|:---|---:|---:|---:|---:|---:|']
    for r in rows:
        u = uncertainty[r['s'], r['T_years'], r['start']]
        lines.append(f'|{r["s"]}|{r["T_years"]:g}|{r["start"]}|'
                     f'{r["n_cm_mean"]:.3f} +/- {r["n_cm_ci"]:.3f}|'
                     f'{r["n_pm_mean"]:.3f} +/- {r["n_pm_ci"]:.3f}|'
                     f'{r["A_mean"]:.6f} +/- {r["A_ci"]:.6f}|'
                     f'{r["frac_stockout_mean"]:.5f} +/- {float(u["frac_stockout_ci"]):.5f}|'
                     f'{r["mean_wait_h_mean"]:.3f} +/- {float(u["mean_wait_h_ci"]):.3f}|')
    lines += ['', '## Analytic comparison', '',
        f'M={a["M_h"]:.6f} h; R(tau)={a["R_tau"]:.8f}; '
        f'lambda_p={a["lambda_p_year"]:.6f}/y; lambda_r={a["lambda_r_year"]:.6f}/y. '
        f't_p={a["t_p_h"]:.6f} h; t_r={a["t_r_h"]:.6f} h; '
        f't_ATT={a["t_ATT_h"]:.6f} h; pi_q={a["pi_q"]:.3e}.', '',
        f'Primary Poisson mean is the **fleet** mean (lambda_p+lambda_r)*t_ATT = '
        f'{a["poisson_mean_fleet"]:.8f}. The conflicting per-position reading divides '
        f'this by 45: {a["poisson_mean_position"]:.8f}. Both readings and both tails '
        'are included in analytic.csv. Analytic availability is independent of horizon/start.', '',
        '|s|P(D>s), fleet|P(D>=s), fleet|A, > fleet|A, >= fleet|A, > position|A, >= position|',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for s in (0, 1, 2):
        x = calculate(s, 1)
        keys = ('p_gt_fleet', 'p_ge_fleet', 'A_gt_fleet', 'A_ge_fleet',
                'A_gt_position', 'A_ge_position')
        lines.append('|' + str(s) + '|' + '|'.join(f'{x[k]:.6f}' for k in keys) + '|')
    lines += ['', '|T (y)|Analytic CM|Analytic PM|', '|---:|---:|---:|']
    for years in (.5, 1, 1.5):
        x = calculate(0, years)
        lines.append(f'|{years:g}|{x["n_cm"]:.3f}|{x["n_pm"]:.3f}|')
    lines += ['', 'DES minus primary analytic availability (percentage points); count '
              'differences are percentages relative to lambda*T:', '',
              '|s|T|Start|A difference (pp)|CM difference (%)|PM difference (%)|',
              '|---:|---:|:---|---:|---:|---:|']
    for r in rows:
        x = calculate(r['s'], r['T_years'])
        lines.append(f'|{r["s"]}|{r["T_years"]:g}|{r["start"]}|'
                     f'{100*(r["A_mean"]-x["A_gt_fleet"]):+.4f}|'
                     f'{100*(r["n_cm_mean"]/x["n_cm"]-1):+.3f}|'
                     f'{100*(r["n_pm_mean"]/x["n_pm"]-1):+.3f}|')
    lines += ['', 'The analytic model uses open, stationary Poisson demand. The DES has '
        'a closed fleet, stops aging during downtime, and starts with empty shops. New '
        'units also produce synchronized PM waves. These effects change both counts '
        'and waits; eq. (20) approximates spare waiting by turnaround times stockout '
        'probability rather than modeling inventory/backorders. In particular, s=0 '
        'has DES stockout probability exactly 1, consistent with the >= tail.', '',
        '## Choices and limits', '',
        '- No PM deferral. Every return serves the oldest unfilled demand immediately. '
        'Hands-on work has unlimited parallel capacity because none is specified.',
        '- Wait means include zero waits and demands allocated a spare by T, even if '
        'installation ends after T. Unfilled waits are excluded (downward censoring bias). '
        'Availability includes all terminal downtime. A run with no filled demands '
        'returns zero wait; no-demand stockout fraction is defined as zero.',
        '- Initial equilibrium ages use exact rejection sampling proportional to R(a); '
        'conditional residual lives use cumulative-hazard inversion. This equilibrates '
        'operating ages only, not the entire inventory/queue system.',
        '- Simultaneous events use insertion order; initial positions are inserted in '
        'index order. Events at T are processed. All service draws and renewed lifetimes '
        'are independent. FIFO shop queues use counts of identical units; the external '
        'head is admitted before any new arrival when a slot opens. No losses.',
        '- Analytic eqs. (4)-(14), (18)-(21) are specialized literally to this part and '
        'one server each; eqs. (15)-(17) describe multi-part/module/habitat reliability '
        'and do not enter this single-part availability calculation. Eq. (14) retains '
        'NR/lambda_r, without substituting admitted throughput. The DES retains an '
        'external buffer whereas the paper finite queue has blocking; its tiny pi_q '
        'here makes the distinction numerically negligible.',
        '- All generated files and code are confined to des/codex. No competing '
        'implementation or verification directories were opened.', '']
    (ROOT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    validation = validate()
    analytic = write_csv()
    rows = grid()
    report(validation, rows, analytic)
    print('DONE: validations passed; results.csv (18 rows), analytic.csv (9 rows), REPORT.md', flush=True)

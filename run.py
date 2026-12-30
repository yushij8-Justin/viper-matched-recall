"""Recompute the paired analysis, sensitivity checks and stratified bootstrap offline."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
import engine as e
from controls import controls
from summarize import report_tables

A = Path(__file__).resolve().parent
from prepare import prepare
from engine import require


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def env_for(folder):
    return dict(os.environ, TMPDIR=str(folder), TMP=str(folder), TEMP=str(folder),
                PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
                OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')


def compare_r(tmp, T, lines, summaries, omissions):
    dest = tmp/'r'
    dest.mkdir()
    subprocess.run(['Rscript', '--vanilla', A/'independent.R', T, dest], check=True)
    checks = []
    for name, attrs, expected in [('pairs',('scenario','panel','i','j'),lines),
                                 ('summary',('scenario',),summaries),
                                 ('influence',('kind','id'),omissions)]:
        def indexed(records):
            keys = {tuple(str(row[f]) for f in attrs): row for row in records}
            require(len(keys) == len(records), 'duplicate R/Python key')
            return keys
        left, right = indexed(expected), indexed(e.rows(dest/(name+'.csv')))
        require(left.keys() == right.keys(), 'R keys differ '+name)
        diffs = []
        for key, record in right.items():
            for var, val in record.items():
                if var in attrs:
                    continue
                orig = left[key][var]
                if orig is None:
                    require(not val, 'R missing value')
                    continue
                err = abs(orig-float(val))
                require(err <= (0 if isinstance(orig, int) else e.TOL), 'R mismatch '+name+'/'+var)
                diffs.append(err)
        checks.append(dict(comparison='R_'+name, rows=len(left), comparisons=len(diffs),
                           max_abs_error=max(diffs), tolerance=e.TOL))
    return checks


def cross_boot(tmp, T, data, actual):
    src, target = tmp/'input.npz', tmp/'check.npz'
    with src.open('xb') as out:
        np.savez(out, **data)
    subprocess.run([sys.executable,'-B',A/'bootstrap_check.py',T,src,target], check=True)
    checks = []
    with np.load(target, allow_pickle=False) as alt:
        for var, values in actual.items():
            other = alt[var]
            require(values.shape == other.shape, 'replicate shape')
            e.close(values, other, 'alternative bootstrap '+var)
            checks.append(dict(comparison='prefix_'+var, rows=len(values), comparisons=values.size,
                               max_abs_error=float(np.abs(values-other).max()), tolerance=e.TOL))
    return checks


def save_csv(dest, name, records):
    with (dest/(name+'.csv')).open('x', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, list(records[0]), lineterminator='\n')
        w.writeheader()
        for row in records:
            require(row.keys() == records[0].keys(), 'inconsistent table '+name)
            w.writerow(row)


def analysis(tmp, dest):
    P = tmp
    T = tmp / "03_data"
    tests = controls()
    archive, designs, audits = e.lock_lists(T/'private')
    require(sum(len(x) for x in archive.values()) == 720, 'list count')
    print('PASS synthetic expansions', tests, 'and original masked lists', flush=True)
    truth = e.labels(T/'private')
    lines, summaries, sets = e.point_estimates(archive, designs, truth)
    primary = [x for x in lines if x['scenario'] == 'main']
    pairs = archive['main']
    require(all(row['zero_C'] == 0 for row in summaries), 'estimable set drift')
    require(sum(x['C'] for x in primary) == 1460 and sum(x['n'] for x in primary) == 13792,
            'original pair denominators')
    omissions = e.influence(pairs, primary, summaries[0]['delta'])
    checks = compare_r(tmp, T, lines, summaries, omissions)
    print('PASS Python vs R for all original pairs, summaries and omissions', flush=True)
    data, strata, fixed = e.resample(designs['main'], pairs, truth, sets['main'],
                                      random_state=(e.CASE_SEED, e.READER_SEED))
    require(len(strata) == 17 and len(fixed) == 3 and sum(truth[k][0] for k in fixed) == 1, 'strata')
    locked, mask_digest = e.lock_bootstrap(pairs, data['case_keys'], data['weights'])
    print('PASS masked bootstrap lists', len(pairs)*e.B, flush=True)
    actual = e.score_bootstrap(pairs, truth, locked, data)
    checks.extend(cross_boot(tmp, T, data, actual))
    print('PASS all draws against separate prefix algorithm and both RNG streams', flush=True)
    tables = report_tables(P, primary, summaries, omissions, actual, strata, fixed, sets['main'])
    tables.update(pairs=lines, sensitivity=summaries, influence=omissions,
                  strata=strata, masks=audits, verification=checks)
    for name, records in tables.items():
        save_csv(dest, name, records)
    files = sorted([*A.glob('*.py'), *A.glob('*.R'), A/'requirements.txt'])
    record = dict(python=platform.python_version(), numpy=np.__version__,
                  R=subprocess.check_output(['Rscript','--vanilla','-e','cat(R.version.string)'],text=True),
                  platform=platform.machine(), engine='PCG64', case_seed=e.CASE_SEED,
                  reader_seed=e.READER_SEED, draws=e.B, synthetic_controls=tests,
                  interval_z=e.Z, bootstrap_cutoffs_sha256=mask_digest,
                  code={p.name:sha(p) for p in files},
                  outputs={p.name:sha(p) for p in sorted(dest.glob('*.csv'))})
    (dest/'manifest.json').write_text(json.dumps(record, indent=2)+chr(10))
    return tables['primary'][0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--observations', type=Path, required=True, help='Original viperObs.csv')
    ap.add_argument('--allocation', type=Path, required=True, help='Original viperObs455.rda')
    ap.add_argument('--output', type=Path, required=True, help='New directory outside this repository')
    ap.add_argument('--jobs', type=int, default=4, help='Concurrent design simulations')
    args = ap.parse_args()
    os.umask(0o077)
    require(sys.version_info[:2] == (3,12) and np.__version__ == '2.5.4', 'Use Python 3.12 and numpy 2.5.4')
    require(__debug__ and not os.environ.get('PYTHONOPTIMIZE'), 'Run without -O')
    require(args.jobs >= 1, 'Use at least one job')
    out = args.output.resolve()
    require(not args.output.is_symlink() and not out.exists() and not out.is_relative_to(A),
            'Choose a new directory outside the repository')
    for path in [args.observations, args.allocation]:
        require(path.is_file() and not path.resolve().is_relative_to(A), 'Keep both inputs outside the repository')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.matched-') as scratch:
        tmp = Path(scratch).resolve()
        os.environ.update(env_for(tmp))
        src = tmp/'03_data'
        src.mkdir()
        prepare(args.observations, src, args.allocation)
        print('PASS local inputs. Running synthetic calibration.', flush=True)
        design = tmp/'02_design/protocol'
        subprocess.run([sys.executable, '-B', A/'design.py', '--output', design,
                        '--jobs', str(args.jobs)], check=True)
        dest = tmp/'aggregate'
        dest.mkdir()
        analysis(tmp, dest)
        subprocess.run(['Rscript', '--vanilla', A/'aggregate_check.R', dest], check=True)
        require(not out.exists(), 'Output exists')
        dest.rename(out)
    print('PASS. Wrote analysis tables and manifest. Temporary inputs removed.')


if __name__ == '__main__':
    main()

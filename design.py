"""Reproduce the prespecified precision and coverage experiments on synthetic panels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
NULLS = {'exchangeable', 'rare_null'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path,
                        help='New directory outside the source repository')
    parser.add_argument('--jobs', type=int, default=min(os.cpu_count() or 1, 4),
                        help='Parallel scenarios, each using a single thread')
    parser.add_argument('--development', action='store_true',
                        help='Also rerun the six exploratory design scenarios')
    args = parser.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(HERE) or out.exists() or args.output.is_symlink():
        parser.error('Choose a new directory outside the repository')
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        parser.error('Run without Python optimisation to retain validation checks')
    os.umask(0o077)
    out.mkdir(parents=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1',
               TMPDIR=str(out), TEMP=str(out), TMP=str(out))
    with TemporaryDirectory(dir=out) as tmp_name:
        tmp = Path(tmp_name)

        def execute(dest, script, *argv):
            with (tmp / dest).open('xb') as output:
                subprocess.run([sys.executable, '-B', HERE / script, *argv],
                               stdout=output, env=env, check=True)

        def scenario(name):
            execute(name + '.trial', 'validation.py', 'trial', name)
            if name not in NULLS:
                execute(name + '.ref', 'validation.py', 'ref', name)
            if args.development and name in development:
                execute(name + '.trials', 'synthetic.py', name,
                        '--worlds', '1000', '--draws', '499', '--mode', '1')
                execute(name + '.long', 'synthetic.py', name,
                        '--worlds', '1', '--draws', '20000', '--mode', '3')
                if name not in NULLS:
                    execute(name + '.reference', 'synthetic.py', name,
                            '--worlds', '10000', '--draws', '0', '--mode', '2')
            print('Completed', name, flush=True)

        development = ('moderate', 'coarse', 'exchangeable', 'small', 'rank_favored', 'rare_null')
        scenarios = ('moderate', 'coarse', 'weak', 'sparse_signal',
                     'rank_favored', 'small', 'exchangeable', 'rare_null')
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(scenario, scenarios))
        execute('precision_benchmark.tsv', 'sample_size_calc.py')
        if args.development:
            execute('development.tsv', 'design_summary.py', tmp)
        execute('validation.tsv', 'validation.py', 'summary', tmp)
        for artifact in tmp.glob('*.tsv'):
            artifact.rename(out / artifact.name)


if __name__ == '__main__':
    main()

"""Run the exploratory analysis or check its saved results."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'


def execute(label, arguments, work, env, summary):
    """Stream a step to the terminal and keep the same output in its log."""
    print(f'\n[{label}]', flush=True)
    started = time.monotonic()
    log_path = work / 'logs' / f'{label}.log'
    with log_path.open('w', encoding='utf-8') as log:
        with subprocess.Popen(
            [sys.executable, *map(str, arguments)], cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace',
        ) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
            code = process.wait()
    summary['steps'].append({
        'step': label, 'exit_code': code,
        'seconds': round(time.monotonic() - started, 2),
        'log': f'logs/{label}.log',
    })
    if code:
        raise RuntimeError(f'{label} failed (exit {code}); see {log_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', choices=['verify', 'reproduce', 'test'], default='verify',
                        help='verify saved results (default), reproduce experiments, or run tests')
    parser.add_argument('--out', type=Path, help='new run directory; must not already exist')
    args = parser.parse_args()
    if sys.flags.optimize:
        parser.error('Run without -O or -OO: the analysis checks use assertions.')

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    work = (args.out or ROOT / 'outputs' / f'{args.mode}_{stamp}').resolve()
    protected = ['src', 'tests', 'inputs', 'reference_results', 'reference_v2', 'docs', 'checks']
    if work == ROOT or any(work.is_relative_to(ROOT / name) for name in protected):
        parser.error('Choose an output directory outside the package source and reference folders.')
    if work.exists():
        parser.error(f'Output directory already exists: {work}. Choose a new directory.')

    dependencies = ['numpy', 'pandas', 'scikit-learn', 'scipy', 'matplotlib']
    versions = {}
    for name in dependencies:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            parser.error(f'Missing {name}; install requirements-lock.txt in this Python environment.')
    required = [ROOT / 'inputs/url_train.csv']
    if args.mode != 'test':
        required.extend([ROOT / 'inputs/news_headline_crawlers.zip',
                         ROOT / 'reference_v2/audit.json'])
    if args.mode == 'verify':
        required.append(ROOT / 'reference_results/paired_predictions.csv')
    for path in required:
        if not path.is_file():
            parser.error(f'Missing package file: {path}')

    (work / 'logs').mkdir(parents=True)
    results = work / 'results'
    env = os.environ.copy()
    env['PYTHONPATH'] = str(SRC) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        env.setdefault(name, '2')
    summary = {'mode': args.mode, 'started_utc': datetime.now(timezone.utc).isoformat(),
               'python': platform.python_version(), 'packages': versions,
               'thread_limits': {k: env[k] for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
               'status': 'RUNNING', 'steps': []}
    print(f'Mode: {args.mode}\nOutput: {work}', flush=True)
    try:
        execute('01_tests', ['-m', 'unittest', 'discover', '-s', ROOT / 'tests', '-p', 'test_*.py', '-v'],
                work, env, summary)
        if args.mode != 'test':
            if args.mode == 'verify':
                shutil.copytree(ROOT / 'reference_results', results)
            else:
                execute('02_analysis', [SRC / 'run_analysis.py', '--crawl-zip', ROOT / 'inputs/news_headline_crawlers.zip',
                                        '--starter-csv', ROOT / 'inputs/url_train.csv', '--out', results], work, env, summary)
            execute('03_manifest', [SRC / 'check_manifest.py', '--crawl-zip', ROOT / 'inputs/news_headline_crawlers.zip',
                                    '--results', results], work, env, summary)
            execute('04_core_results', [SRC / 'verify_results.py', '--results', results,
                                       '--reference', ROOT / 'reference_v2'], work, env, summary)
            if args.mode == 'reproduce':
                execute('05_explain_shift', [SRC / 'explain_shift.py', '--crawl-zip', ROOT / 'inputs/news_headline_crawlers.zip',
                                            '--results', results], work, env, summary)
            execute('06_explanation_check', [SRC / 'verify_explanation.py', '--results', results], work, env, summary)
            if args.mode == 'reproduce':
                execute('07_overview_figure', [SRC / 'make_analysis_figure.py', '--results', results], work, env, summary)
        summary['status'] = 'PASS'
    except Exception as exc:
        summary['status'] = 'FAIL'
        summary['error'] = str(exc)
        print(str(exc), file=sys.stderr)
    finally:
        summary['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (work / 'run_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f"\n{summary['status']}: {work / 'run_summary.json'}", flush=True)
    return 0 if summary['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())

#!/usr/bin/env python3
"""Profile existing standalone Noir projects. Python >= 3.11, GNU time.

This script never creates or edits Noir source files or Prover.toml files.
See README.md for coverage, compatibility, measurement and resume semantics.
"""
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parent
LIBS = ('fixedPoint', 'fraction', 'noir_mpc', 'sparq', 'wad', 'zkfloat', 'ssfp')
DISPLAY = dict(fixedPoint='NFP', fraction='Frac.', noir_mpc='MPC', sparq='IEE',
               wad='WAD', zkfloat='ZKF', ssfp='SSFP')
OPERATIONS = ('addition', 'subtraction', 'multiplication', 'inversion',
              'division', 'comparison_equals', 'comparison_greater',
              'absolute', 'square_root', 'exp', 'ln',
              'sum_of_products', 'product_of_sums')
COMPOSITE = ('sum_of_products', 'product_of_sums')
MODES = ('inversion', 'division', 'ln')
STAGES = ('compile', 'info', 'gates', 'execute', 'vk_gen', 'prove', 'verify')
SCHEME = 'ultra_honk'
TIME = '/usr/bin/time'
@dataclass(frozen=True)
class Case:
    library: str
    operation: str
    n: int
    checks: str = 'native'
    mode: str = 'default'
    skip_reason: str = ''

    @property
    def name(self):
        parts = [self.library, self.operation]
        if self.operation in COMPOSITE:
            parts.append(str(self.n))
        if self.mode != 'default':
            parts.append(self.mode)
        if self.library == 'ssfp':
            parts.append(self.checks)
        return '_'.join(parts)

    def identity(self):
        return dict(case=self.name, library=self.library, display_library=DISPLAY[self.library],
                    operation=self.operation, N=self.n, checks=self.checks, mode=self.mode,
                    skip_reason=self.skip_reason)

    @property
    def path(self):
        return ROOT / f'{self.library}_operations' / self.name

    @property
    def package(self):
        return tomllib.loads((self.path / 'Nargo.toml').read_text())['package']['name']


def all_cases():
    """Discover the real project folders. Never generate/overwrite a circuit."""
    excluded = {f'fraction_{op}_1000': Case(
        'fraction', op, 1000, skip_reason='Excluded a priori: previous compilation exited 137'
    ) for op in COMPOSITE}
    discovered = []
    for lib in LIBS:
        group = ROOT / f'{lib}_operations'
        for path in sorted(group.glob(f'{lib}_*')):
            if path.name in excluded:
                continue  # do not run it even if a folder is manually added
            if not (path/'src/main.nr').is_file():
                continue
            if not (path/'Nargo.toml').is_file() or not (path/'Prover.toml').is_file():
                raise ValueError(f'Missing Nargo.toml or Prover.toml in {path}')
            match = re.search(r'global\s+N\s*:\s*u32\s*=\s*(\d+)\s*;', (path/'src/main.nr').read_text())
            if not match:
                raise ValueError(f'Cannot read N from {path}/src/main.nr')
            n = int(match.group(1))
            op = path.name[len(lib)+1:]
            checks, mode = 'native', 'default'
            if lib == 'ssfp':
                op, checks = op.rsplit('_', 1)
                if checks not in ('checked', 'unchecked'):
                    raise ValueError(f'Missing SSFP check variant in {path.name}')
                if op.endswith(('_fast', '_precise', '_reset')):
                    op, mode = op.rsplit('_', 1)
            if op.endswith(f'_{n}'):
                op = op[:-(len(str(n))+1)]
            if op not in OPERATIONS:
                raise ValueError(f'Unknown operation: {path.name}')
            if mode == 'reset' and (lib != 'ssfp' or op != 'sum_of_products'):
                raise ValueError(f'Reset mode is only defined for SSFP sum of products: {path.name}')
            case = Case(lib, op, n, checks, mode)
            if case.name != path.name:
                raise ValueError(f'Project name is inconsistent with N or variant: {path.name}')
            # Input files are part of the actual project and are never regenerated.
            data = tomllib.loads((path/'Prover.toml').read_text())
            if not data or any(not isinstance(v,list) or len(v)!=n for v in data.values()):
                raise ValueError(f'Input arrays must all have length N={n}: {path}')
            discovered.append(case)
    discovered.extend(excluded.values())
    yield from sorted(discovered, key=lambda c: (LIBS.index(c.library),
                     OPERATIONS.index(c.operation), c.n, c.mode, c.checks))


def selected_cases(args):
    return [c for c in all_cases()
            if (not args.library or c.library in args.library)
            and (not args.operation or c.operation in args.operation)
            and (not args.n or c.n in args.n)
            and (not args.mode or c.mode in args.mode)
            and (not args.checks or c.checks in args.checks)]


def parse_gates(stdout):
    """Extract EXACT ACIR and gate counts; do not substitute padded circuit sizes."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{', stdout):
        try:
            obj, _ = decoder.raw_decode(stdout[match.start():])
            funcs = obj.get('functions')
            if not isinstance(funcs, list) or not funcs:
                continue
            counts = [(f['acir_opcodes'], f['circuit_size']) for f in funcs]
            if all(type(a) is int and type(g) is int and a >= 0 and g >= 0 for a,g in counts):
                return sum(a for a,g in counts), sum(g for a,g in counts)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    raise ValueError('Could not parse acir_opcodes/circuit_size from bb gates stdout')


def utc_stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def timed(stage, command, path, logs, row, time_executable):
    out = logs / f'{stage}.stdout.log'
    err = logs / f'{stage}.stderr.log'
    timing = logs / f'{stage}.time.log'
    with (logs/'commands.log').open('a', encoding='utf-8') as f:
        f.write(f'{stage}: {shlex.join(command)}\n')
    print(f'    {stage}', flush=True)
    with out.open('w') as stdout, err.open('w') as stderr:
        proc = subprocess.run([time_executable, '-o', str(timing), '-f', '%e %M', *command],
                              cwd=path, stdout=stdout, stderr=stderr,
                              env={**os.environ, 'LC_ALL':'C', 'NO_COLOR':'1'})
    row[f'{stage}_exit_code'] = proc.returncode
    if timing.exists():
        match = re.search(r'^([0-9]+(?:\.[0-9]+)?)\s+(\d+)\s*$', timing.read_text(), re.M)
        if match:
            row[f'{stage}_time_s'] = match[1]
            row[f'{stage}_peak_ram_kib'] = match[2]
    if proc.returncode:
        raise RuntimeError(f'{stage} exited with code {proc.returncode}; see stderr log')
    if f'{stage}_time_s' not in row:
        raise RuntimeError(f'{stage}: GNU time metrics missing; see timing log')
    return out


def commands(case, args):
    nargo, bb = args.nargo, args.bb
    circuit, witness = f'target/{case.package}.json', f'target/{case.package}.gz'
    if args.check_only:
        return [('check', [nargo, 'check'])]
    stages = [
        ('compile', [nargo, 'compile', '--silence-warnings', '--force']),
        ('info', [nargo, 'info', '--silence-warnings']),
        ('gates', [bb, 'gates', '-s', SCHEME, '-b', circuit]),
        ('execute', [nargo, 'execute', '--silence-warnings']),
        ('vk_gen', [bb, 'write_vk', '-s', SCHEME, '-b', circuit, '-o', 'target/']),
        ('prove', [bb, 'prove', '-s', SCHEME, '-b', circuit, '-w', witness,
                   '-k', 'target/vk', '-o', 'target/']),
    ]
    if not args.no_verify:
        stages.append(('verify', [bb, 'verify', '-s', SCHEME, '-k', 'target/vk',
                                  '-p', 'target/proof', '-i', 'target/public_inputs']))
    return stages


def run_case(case, run, args, output, versions):
    path = case.path
    logs = output/'logs'/case.name/f'run_{run:03d}'
    if logs.exists():  # interrupted run: preserve its partial logs rather than overwrite
        logs.rename(logs.with_name(logs.name + '_interrupted_' + utc_stamp()))
    logs.mkdir(parents=True, exist_ok=False)
    row = {**case.identity(), 'run': run, 'status': 'PASS',
           'nargo_version': versions[0], 'bb_version': versions[1], 'scheme': SCHEME,
           'log_dir': str(logs.relative_to(output))}
    target = path/'target'
    stage = 'setup'
    try:
        # Force independent circuit/VK/proof generation for EACH repeat.
        if target.exists():
            shutil.rmtree(target)
        for stage, command in commands(case, args):
            out = timed(stage, command, path, logs, row, args.time)
            if stage == 'gates':
                row['acir_opcodes'], row['bb_gates'] = parse_gates(out.read_text(errors='replace'))
    except (OSError, RuntimeError, ValueError) as exc:
        row.update(status='FAIL', failed_stage=stage, error=str(exc))
        print(f'    FAIL: {exc}', flush=True)
    finally:
        if not args.keep_target and target.exists():
            shutil.rmtree(target)
    return row


ID_FIELDS = ['case','library','display_library','operation','N','checks','mode','skip_reason']
ALL_STAGES = (*STAGES,'check')
RAW_FIELDS = [*ID_FIELDS,'run','status','failed_stage','error','nargo_version','bb_version',
              'scheme','acir_opcodes','bb_gates','log_dir']
for stage in ALL_STAGES:
    RAW_FIELDS += [f'{stage}_time_s',f'{stage}_peak_ram_kib',f'{stage}_exit_code']
SUMMARY_FIELDS = [*ID_FIELDS,'status','planned_runs','attempted_runs','successful_runs','failed_runs',
                  'nargo_version','bb_version','scheme','acir_opcodes','bb_gates',
                  'acir_opcodes_mean','bb_gates_mean','counts_consistent','count_samples',
                  'acir_opcodes_min','acir_opcodes_max','bb_gates_min','bb_gates_max']
for stage in ALL_STAGES:
    SUMMARY_FIELDS += [f'{stage}_samples',f'{stage}_time_s_mean',f'{stage}_time_s_stddev',
                       f'{stage}_peak_ram_kib_mean',f'{stage}_peak_ram_mib_mean',
                       f'{stage}_peak_ram_mib_stddev']


def fmean(values):
    return round(statistics.fmean(values), 8) if values else ''


def stdev(values):
    return round(statistics.stdev(values), 8) if len(values) > 1 else ''


def mean_row(case, rows, repeats, versions):
    count = len(rows)
    passed = sum(r['status']=='PASS' for r in rows)
    status = ('SKIPPED' if case.skip_reason else
              'PENDING' if not count else 'RUNNING' if count<repeats else
              'PASS' if passed==repeats else 'FAIL' if not passed else 'PARTIAL')
    out = {**case.identity(), 'status': status, 'planned_runs': 0 if case.skip_reason else repeats,
           'attempted_runs': count,'successful_runs':passed,'failed_runs':count-passed,
           'nargo_version':versions[0],'bb_version':versions[1],'scheme':SCHEME}
    pairs = [(int(r['acir_opcodes']),int(r['bb_gates'])) for r in rows
             if r.get('acir_opcodes') not in ('',None) and r.get('bb_gates') not in ('',None)]
    out['count_samples'] = len(pairs)
    if pairs:
        consistent = len(set(pairs)) == 1
        out['counts_consistent'] = str(consistent).lower()
        for key, vals in zip(('acir_opcodes','bb_gates'), zip(*pairs)):
            out[key] = vals[0] if consistent else ''
            out[key+'_mean'] = fmean(vals)
            out[key+'_min'], out[key+'_max'] = min(vals),max(vals)
    for stage in ALL_STAGES:
        # Average only successful executions of THIS stage, even if a later stage fails.
        valid = [r for r in rows if str(r.get(stage+'_exit_code'))=='0'
                 and r.get(stage+'_time_s') not in ('',None)
                 and r.get(stage+'_peak_ram_kib') not in ('',None)]
        times = [float(r[stage+'_time_s']) for r in valid]
        ram = [int(r[stage+'_peak_ram_kib']) for r in valid]
        out.update({
            stage+'_samples': len(valid),
            stage+'_time_s_mean': fmean(times),
            stage+'_time_s_stddev': stdev(times),
            stage+'_peak_ram_kib_mean': fmean(ram),
            stage+'_peak_ram_mib_mean': fmean([v/1024 for v in ram]),
            stage+'_peak_ram_mib_stddev': stdev([v/1024 for v in ram]),
        })
    return out


def write_summary(output, cases, grouped, repeats, versions):
    tmp = output/'results.csv.tmp'
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for case in cases:
            writer.writerow(mean_row(case,grouped[case.name],repeats,versions))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(output/'results.csv')


def hash_tree(folder, include_lock=True):
    """Fingerprint relevant library source/manifests, excluding generated artifacts."""
    folder = folder.resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f'Missing library folder: {folder}')
    h = hashlib.sha256()
    files = []
    for base, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('target','node_modules','results')]
        for name in names:
            p = Path(base)/name
            if p.suffix == '.nr' or name == 'Nargo.toml' or (include_lock and name == 'Nargo.lock'):
                files.append(p)
    if not files:
        raise ValueError(f'No Noir source found in {folder}')
    for p in sorted(files):
        h.update(p.relative_to(folder).as_posix().encode()+b'\0')
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def fingerprints(cases):
    """Fingerprint actual path dependencies and record Git dependencies in manifests."""
    result = {}
    local_hashes = {}
    for case in cases:
        if case.skip_reason:
            continue
        deps = tomllib.loads((case.path/'Nargo.toml').read_text()).get('dependencies', {})
        for alias, dep in deps.items():
            key = f'{case.library}:{alias}'
            if isinstance(dep,dict) and 'path' in dep:
                folder = (case.path/dep['path']).resolve()
                if not (folder/'Nargo.toml').is_file():
                    raise FileNotFoundError(f'{case.name}: missing dependency {folder}/Nargo.toml')
                if folder not in local_hashes:
                    local_hashes[folder] = hash_tree(folder, include_lock=False)
                info = {'path':str(folder),'source_sha256':local_hashes[folder]}
            else:
                info = dep
            if key in result and result[key]!=info:
                raise ValueError(f'Inconsistent dependency {key} among selected cases')
            result[key] = info
    return result


def hardware():
    def read(path):
        try: return Path(path).read_text(errors='replace')
        except OSError: return ''
    cpu = re.search(r'^model name\s*:\s*(.+)$',read('/proc/cpuinfo'),re.M)
    mem = re.search(r'^MemTotal:\s*(\d+)\s*kB',read('/proc/meminfo'),re.M)
    return {'platform':platform.platform(),'kernel':platform.release(),'logical_cores':os.cpu_count(),
            'cpu_model':cpu.group(1) if cpu else None,'ram_kib':int(mem.group(1)) if mem else None,
            'os_release':read('/etc/os-release'),
            'thread_environment':{k:os.environ.get(k) for k in
                ('RAYON_NUM_THREADS','OMP_NUM_THREADS','HARDWARE_CONCURRENCY')}}


def version(executable):
    return subprocess.check_output([executable,'--version'],text=True,stderr=subprocess.STDOUT).strip().replace('\n',' | ')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library', choices=LIBS, action='append')
    p.add_argument('--operation', choices=OPERATIONS, action='append')
    p.add_argument('--n', type=int, choices=(10,100,1000), action='append')
    p.add_argument('--mode', choices=('default','fast','precise','reset'), action='append')
    p.add_argument('--checks', choices=('native','checked','unchecked'), action='append')
    p.add_argument('--repeats', type=int, default=None, help='Default: 40 (1 in --check-only)')
    p.add_argument('--output', type=Path, help='New output directory (must not exist)')
    p.add_argument('--resume', type=Path, help='Continue an interrupted run; use original selection/options')
    p.add_argument('--nargo', default='nargo')
    p.add_argument('--bb', default='bb')
    p.add_argument('--time', default=TIME, help='GNU time executable (default: /usr/bin/time)')
    p.add_argument('--no-verify', action='store_true')
    p.add_argument('--keep-target', action='store_true', help='Retain last artifact per case; can be large')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--list', action='store_true', help='List cases without requiring libraries or tools')
    args=p.parse_args()
    args.repeats = args.repeats if args.repeats is not None else (1 if args.check_only else 40)
    if args.repeats < 1: p.error('--repeats must be at least one')
    if args.resume and (args.output or args.list):
        p.error('--resume cannot be combined with --output or --list')
    try:
        cases=selected_cases(args)
    except (ValueError,OSError) as exc:
        p.error(str(exc))
    if not cases: p.error('No matching cases')
    active=[c for c in cases if not c.skip_reason]
    if args.list:
        for c in cases:
            print(f'{c.name:52} N={c.n:<4}' + (f' SKIPPED: {c.skip_reason}' if c.skip_reason else ''))
        print(f'{len(active)} runnable; {len(cases)-len(active)} skipped; {len(active)*args.repeats} planned runs')
        return 0
    try:
        sources=fingerprints(cases)
    except (ValueError,OSError) as exc:
        p.error(str(exc))
    versions=('not run','not run')
    if active:
        for attr in ('nargo',) if args.check_only else ('nargo','bb'):
            exe=shutil.which(getattr(args,attr))
            if not exe: p.error(f'Required executable not found: {getattr(args,attr)}')
            # Do not resolve symlinks: version managers may dispatch using argv[0].
            setattr(args,attr,os.path.abspath(exe))
        time_path=shutil.which(args.time)
        if not time_path: p.error(f'GNU time executable not found: {args.time}; install the time package')
        args.time=os.path.abspath(time_path)
        check=subprocess.run([args.time,'--version'],capture_output=True,text=True)
        if check.returncode or 'GNU' not in check.stdout: p.error('GNU /usr/bin/time required')
        versions=(version(args.nargo), 'not run' if args.check_only else version(args.bb))
    print(f'Nargo: {versions[0]}\nBB: {versions[1]}', flush=True)
    output=(args.resume or args.output or ROOT/'results'/utc_stamp()).expanduser().resolve()
    config={'cases':[c.identity() for c in cases],'repeats':args.repeats,'scheme':SCHEME,
            'versions':list(versions),'check_only':args.check_only,'no_verify':args.no_verify,
            'sources':sources,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if not args.resume:
        output.mkdir(parents=True,exist_ok=False)
    elif not output.is_dir():
        p.error(f'Resume directory not found: {output}')
    # Guard against concurrent writers; lock is released automatically on process exit.
    with (ROOT/'.benchmark.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: p.error('Another runner is using these shared project folders')
        meta_path=output/'metadata.json'
        if args.resume:
            old=json.loads(meta_path.read_text())
            if old['config']!=config:
                p.error('Resume settings, selected cases, source hashes or toolchain differ; use original settings or start a new result directory.')
            if old['hardware']!=hardware():
                p.error('Resume hardware/OS/thread environment differs; start a new result directory.')
            for c in active:
                path=c.path
                if hash_tree(path,include_lock=False)!=old['projects_sha256'][c.name] or hashlib.sha256((path/'Prover.toml').read_bytes()).hexdigest()!=old['prover_sha256'][c.name]:
                    p.error(f'Project or inputs changed: {c.name}')
        else:
            meta={'config':config,'argv':sys.argv,'started_utc':datetime.now(timezone.utc).isoformat(),
                  'hardware':hardware(),
                  'projects_sha256':{c.name:hash_tree(c.path,include_lock=False) for c in active},
                  'prover_sha256':{c.name:hashlib.sha256((c.path/'Prover.toml').read_bytes()).hexdigest() for c in active}}
            meta_path.write_text(json.dumps(meta,indent=2)+'\n')
        grouped={c.name:[] for c in cases}
        raw=output/'results_raw.csv'
        if args.resume:
            if not raw.exists(): p.error('Raw CSV is missing; cannot resume safely')
            with raw.open(newline='') as f:
                reader=csv.DictReader(f)
                if reader.fieldnames!=RAW_FIELDS: p.error('Raw CSV header mismatch')
                seen=set()
                for r in reader:
                    if None in r or any(v is None for v in r.values()) or r['case'] not in grouped:
                        p.error('Raw CSV contains a malformed row; inspect it before resuming.')
                    run=int(r['run'])
                    key=r['case'],run
                    if key in seen or not 1<=run<=args.repeats or r['status'] not in ('PASS','FAIL'):
                        p.error(f'Invalid/duplicate raw CSV run: {key}')
                    seen.add(key)
                    grouped[r['case']].append(r)
        print(f'{len(active)} cases × {args.repeats} runs; {len(cases)-len(active)} excluded; results: {output}',flush=True)
        with raw.open('a' if args.resume else 'w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=RAW_FIELDS)
            if not args.resume:
                writer.writeheader(); f.flush(); os.fsync(f.fileno())
            write_summary(output,cases,grouped,args.repeats,versions)
            try:
                for c in active:
                    completed={int(r['run']) for r in grouped[c.name]}
                    for run in range(1,args.repeats+1):
                        if run in completed: continue
                        print(f'[{c.name}] run {run}/{args.repeats}',flush=True)
                        r=run_case(c,run,args,output,versions)
                        writer.writerow(r); f.flush(); os.fsync(f.fileno())
                        grouped[c.name].append(r)
                        write_summary(output,cases,grouped,args.repeats,versions)
            except KeyboardInterrupt:
                print(f'Interrupted. Completed runs are saved in {output}; use --resume with original options.',file=sys.stderr)
                return 130
        failures=sum(r['status']!='PASS' for rows in grouped.values() for r in rows)
        print(f'Means: {output/"results.csv"}; raw: {raw}; failed runs: {failures}',flush=True)
        return int(bool(failures))


if __name__ == '__main__':
    sys.exit(main())

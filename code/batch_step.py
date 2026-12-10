"""Batch STEP recognition with isolated workers, resumable outputs and bounded diagnostics."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'cdcy.batch.v1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def json_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name+'.tmp')
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(8):
        try:
            staging.replace(path)
            break
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.02*(attempt+1))  # short-lived Windows viewer/AV sharing locks


def inside(path, parent):
    return path == parent or parent in path.parents


@contextmanager
def output_lock(output):
    # Keep one fixed lock file: OS locks are released even after a crashed run.
    with (output/'.batch.lock').open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('Another batch is using this output folder') from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def run_stage(command, cwd, logfile, timeout):
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    with Path(logfile).open('wb') as log:
        process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=flags, env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            if process.poll() is None:
                if os.name == 'nt':
                    subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=flags, timeout=15, check=False)
                else:
                    process.kill()
                process.wait(timeout=15)
            raise
    if code:
        raise RuntimeError(f'Worker exited with code {code}: {Path(logfile).read_text(encoding="utf-8", errors="replace")[-3000:]}')


def review_for(source, relative, reviews):
    nested = reviews / (relative.as_posix()+'.review.json')
    fallback = reviews / (source.name+'.review.json')
    return nested if nested.is_file() else fallback if fallback.is_file() else None


def pipeline_key(executable, pwsh):
    code = {name: sha256(ROOT/'code'/name) for name in
            ('batch_step.py', 'analysis_situs_probe.ps1', 'extract_step.py', 'step_features.py', 'requirements.txt')}
    runtime_files = [executable, *sorted(executable.parent.glob('*.dll')),
                     *sorted((executable.parent/'tcl').glob('*.tcl'))]
    payload = {'code': code, 'python': sys.version, 'python_exe': sha256(sys.executable),
               'ocp': importlib.metadata.version('cadquery-ocp'),
               'pwsh': sha256(pwsh),
               'asitus': {str(p.relative_to(executable.parent)): sha256(p) for p in runtime_files}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def process_model(source, work, review, executable, pwsh, timeout):
    candidate_dir = work/'recognition'
    run_stage([pwsh, '-NoProfile', '-File', str(ROOT/'code/analysis_situs_probe.ps1'),
               '-InputPath', str(source), '-Executable', str(executable),
               '-OutputDirectory', str(candidate_dir), '-ExportGeometry',
               '-TimeoutSeconds', str(timeout)], ROOT, work/'recognition.log', timeout+15)
    result = work/'features.json'
    command = [sys.executable, str(ROOT/'code/extract_step.py'), str(source),
               '--analysis-situs-result', str(candidate_dir/'result.json'),
               '--no-auto-review', '--output', str(result)]
    if review is not None:
        command.extend(['--review', str(review)])
    run_stage(command, ROOT, work/'extraction.log', timeout)
    data = json_read(result)
    if not data['shape_valid'] or 'manufacturing' not in data:
        raise ValueError('Worker did not produce valid associated geometry')
    return data


def owned_output(path, input_root, relative):
    if not path.exists():
        return True
    try:
        batch = json_read(path).get('batch', {})
        return batch.get('schema') == SCHEMA and batch.get('input_root') == str(input_root) and batch.get('relative_source') == relative
    except (OSError, ValueError):
        return False


def model_summary(data):
    manufacturing = data['manufacturing']
    unmapped = manufacturing['face_mapping'].get('unmapped_candidates', {})
    ungrouped = manufacturing.get('candidate_faces_not_grouped', {})
    return {**manufacturing['summary'], 'pmi_status': data['pmi']['status'],
            'no_feature_records': not bool(manufacturing['features']),
            'unmapped_candidate_face_count': sum(len(v) for v in unmapped.values()),
            'ungrouped_candidate_face_count': sum(len(v) for v in ungrouped.values()),
            'unlinked_pmi_count': len(manufacturing.get('unlinked_pmi_labels', [])),
            'coverage': manufacturing['status']}


def run_batch(input_dir, output_dir, *, executable, pwsh, reviews=None, recursive=True,
              force=False, retry_failed=False, timeout=180, keep_debug=False,
              worker=process_model, engine_key=None, only=None):
    input_root, output = Path(input_dir).resolve(), Path(output_dir).resolve()
    if not input_root.is_dir():
        raise ValueError(f'Input folder does not exist: {input_root}')
    if inside(input_root, output):
        raise ValueError('Output must not be the input folder or its parent')
    if force and retry_failed:
        raise ValueError('--force and --retry-failed cannot be combined')
    if not 1 <= timeout <= 86400:
        raise ValueError('Timeout must be between 1 and 86400 seconds')
    reviews = Path(reviews or ROOT/'data/reviews').resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output/'batch-summary.json'
    with output_lock(output):
        previous = json_read(manifest_path) if manifest_path.exists() else {}
        if previous and (previous.get('schema') != SCHEMA or previous.get('input_root') != str(input_root)):
            raise ValueError('This output folder belongs to another batch/input root')
        if retry_failed and not previous:
            raise ValueError('--retry-failed requires an existing batch summary')
        files = sorted((p for p in (input_root.rglob('*') if recursive else input_root.iterdir())
                        if p.is_file() and not p.is_symlink() and p.suffix.lower() in ('.step', '.stp')
                        and inside(p.resolve(), input_root) and not inside(p.resolve(), output)), key=lambda p: p.relative_to(input_root).as_posix().casefold())
        old = {item['relative_source']: item for item in previous.get('items', [])}
        selected_names={str(name).replace('\\','/') for name in only} if only else None
        if selected_names and selected_names-{p.relative_to(input_root).as_posix() for p in files}:
            raise ValueError('--only contains files not found in the input folder')
        engine = engine_key or pipeline_key(Path(executable), pwsh)
        items = []
        manifest = {'schema': SCHEMA, 'input_root': str(input_root), 'output_root': str(output),
                    'pipeline_key': engine, 'status': 'running', 'items': items,
                    'notes': ['Successful processing does not imply complete feature coverage.',
                              'Missing design tolerances remain null; no AI calls are made.']}

        def save(status='running'):
            manifest['status'] = status
            manifest['updated_at'] = datetime.now(timezone.utc).isoformat()
            visited = {item['relative_source'] for item in items}
            pending = []
            for source in files:
                rel = source.relative_to(input_root).as_posix()
                if rel not in visited:
                    pending.append({**old.get(rel, {'state': 'pending'}),
                                    'relative_source': rel, 'outcome': 'pending'})
            manifest['items'] = items + pending
            manifest['counts'] = {key: sum(i.get('outcome') == key for i in manifest['items'])
                                  for key in ('processed', 'skipped', 'failed', 'not_selected', 'processing', 'pending')}
            manifest['counts']['discovered'] = len(files)
            manifest['counts']['review_models'] = sum(i.get('state') == 'success' and
                    any(i.get('summary', {}).get(key, 0) for key in
                        ('needs_review', 'unmapped_candidate_face_count', 'ungrouped_candidate_face_count', 'unlinked_pmi_count', 'no_feature_records')) for i in items)
            json_write(manifest_path, manifest)

        save()
        try:
            for index, source in enumerate(files, 1):
                relative_path = source.relative_to(input_root)
                relative = relative_path.as_posix()
                destination = (output/'models'/Path(relative+'.json')).resolve()
                if not inside(destination, output/'models'):
                    raise ValueError('Output resolved outside the models folder')
                entry = {'relative_source': relative, 'output': destination.relative_to(output).as_posix(),
                         'state': 'processing', 'outcome': 'processing'}
                prior = old.get(relative, {})
                if ((selected_names is not None and relative not in selected_names) or
                        (retry_failed and prior.get('state') not in ('failed', 'processing'))):
                    entry = {**prior, **{'relative_source': relative, 'outcome': 'not_selected'}}
                    entry.setdefault('state', 'not_processed')
                    items.append(entry); save()
                    continue
                items.append(entry)
                started = time.monotonic()
                can_replace = False
                try:
                    source_hash = sha256(source)
                    review = review_for(source, relative_path, reviews)
                    review_hash = sha256(review) if review else None
                    fingerprint = hashlib.sha256(json.dumps([source_hash, engine, review_hash]).encode()).hexdigest()
                    entry.update(source_sha256=source_hash, processing_key=fingerprint,
                                 review_file=str(review) if review else None)
                    can_replace = owned_output(destination, input_root, relative)
                    if not can_replace:
                        raise ValueError(f'Refusing to overwrite an unrelated file: {destination}')
                    if (not force and prior.get('state') == 'success' and prior.get('processing_key') == fingerprint
                            and destination.is_file() and sha256(destination) == prior.get('output_sha256')):
                        entry.update(state='success', outcome='skipped', output_sha256=prior['output_sha256'],
                                     summary=prior['summary'])
                        print(f'[{index}/{len(files)}] SKIP {relative}', flush=True)
                        continue
                    save()  # interruption here will cause a retry on the next run
                    print(f'[{index}/{len(files)}] RUN {relative}', flush=True)
                    with tempfile.TemporaryDirectory(prefix='cdcy-batch-') as temporary:
                        work = Path(temporary)
                        try:
                            data = worker(source, work, review, Path(executable), pwsh, timeout)
                            if sha256(source) != source_hash or (sha256(review) if review else None) != review_hash:
                                raise ValueError('Source or review changed during processing; retry required')
                            if data['source']['sha256'].lower() != source_hash:
                                raise ValueError('Worker output belongs to another source')
                            data['batch'] = {'schema': SCHEMA, 'input_root': str(input_root),
                                             'relative_source': relative, 'processing_key': fingerprint}
                            summary = model_summary(data)
                            json_write(destination, data)
                        finally:
                            if keep_debug:
                                debug = output/'.debug'/relative
                                # Fixed destination; copy current evidence without creating run versions.
                                debug.mkdir(parents=True, exist_ok=True)
                                shutil.copytree(work, debug, dirs_exist_ok=True)
                    entry.update(state='success', outcome='processed', summary=summary,
                                 output_sha256=sha256(destination))
                    print(f'[{index}/{len(files)}] OK {relative}', flush=True)
                except Exception as error:
                    if can_replace and destination.exists():
                        destination.unlink()  # remove only this tool's superseded result, never input data
                    entry.update(state='failed', outcome='failed', error=f'{type(error).__name__}: {error}'[-4000:])
                    print(f'[{index}/{len(files)}] FAIL {relative}: {entry["error"][-500:]}', flush=True)
                finally:
                    entry['elapsed_seconds'] = round(time.monotonic()-started, 3)
                    save()
        except BaseException:
            save('interrupted')
            raise
        save('completed')
        return manifest


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'data/output/batch')
    parser.add_argument('--executable', type=Path, default=Path('F:/Program Files/ASitus/asiExe.exe'))
    parser.add_argument('--powershell', default=shutil.which('pwsh') or shutil.which('powershell'))
    parser.add_argument('--reviews-dir', type=Path, default=ROOT/'data/reviews')
    parser.add_argument('--no-recursive', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--timeout', type=int, default=180, help='Maximum seconds per recognition/extraction stage')
    parser.add_argument('--keep-debug', action='store_true')
    parser.add_argument('--only', action='append', help='Process only this input-relative filename; repeat for multiple models')
    args = parser.parse_args()
    args.powershell = shutil.which(args.powershell) if args.powershell else None
    if not args.powershell or not args.executable.is_file():
        parser.error('Analysis Situs executable and PowerShell must be installed')
    try:
        manifest = run_batch(args.input_dir, args.output, executable=args.executable.resolve(),
                             pwsh=args.powershell, reviews=args.reviews_dir, recursive=not args.no_recursive,
                             force=args.force, retry_failed=args.retry_failed,
                             timeout=args.timeout, keep_debug=args.keep_debug, only=args.only)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f'Batch error: {error}\n')
    print(json.dumps(manifest['counts'], ensure_ascii=False), flush=True)
    return 1 if any(item.get('state') == 'failed' for item in manifest['items']) else 0


if __name__ == '__main__':
    sys.exit(main())

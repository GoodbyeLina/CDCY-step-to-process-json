"""STEP 模型批量特征识别与几何提取调度器。

职责：
    以独立子进程隔离的方式批量执行 Analysis Situs 候选面探测与 OCP 几何/生产规则提取，
    提供基于指纹缓存的断点续跑、跨平台输出目录排他锁、源文件篡改检测及有界错误诊断。

输入：
    - input_dir：包含 `.step`/`.stp` 模型的根目录（默认递归扫描，排除符号链接与输出目录本身）。
    - executable：Analysis Situs 命令行可执行文件（`asiExe.exe`）路径。
    - pwsh：PowerShell 可执行文件路径（用于驱动 `analysis_situs_probe.ps1`）。
    - reviews：可选的人工复核目录（默认 `data/reviews`），按相对路径或文件名匹配 `.review.json`。

输出：
    - `<output_dir>/batch-summary.json`：批次总清单（含每个模型状态、指纹、摘要与统计计数）。
    - `<output_dir>/models/<相对路径>.json`：单模型完整几何、特征与 PMI 关联结果。
    - `<output_dir>/.debug/<相对路径>/`：仅在开启 `--keep-debug` 时保存当前运行的中间日志与导出件。
"""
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
    """以 1 MiB 分块流式计算文件的 SHA-256 十六进制摘要（小写），避免大文件一次性占满内存。"""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_read(path):
    """读取 JSON 文件；使用 utf-8-sig 兼容 Windows PowerShell 5.1 等工具可能写入的 UTF-8 BOM。"""
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def json_write(path, data):
    """原子化写入 UTF-8（无 BOM）JSON 文件，并禁止 NaN/Infinity 非标准数值。

    采用“先写 .tmp 临时文件再 replace 替换”策略，防止进程中途崩溃留下半截 JSON；
    在 Windows 下针对杀毒软件或文件查看器短暂持有的共享锁，最多重试 8 次。
    """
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
            # Windows 查看器或实时杀毒扫描可能短暂占用目标文件，递增退避等待后重试替换
            time.sleep(0.02*(attempt+1))  # short-lived Windows viewer/AV sharing locks


def inside(path, parent):
    """判断已解析路径 path 是否位于 parent 目录内（含两者相同），用于防越界读写与递归自包含。"""
    return path == parent or parent in path.parents


@contextmanager
def output_lock(output):
    """在输出目录上获取进程级非阻塞排他文件锁，防止多个批处理同时写入同一目录。

    前置假设：output 目录已创建。
    设计要点：始终复用固定文件 `.batch.lock`，由操作系统维护锁生命周期——
    即使进程异常崩溃或被强杀，OS 也会自动释放锁，不会残留导致死锁的僵尸锁文件。
    """
    # Keep one fixed lock file: OS locks are released even after a crashed run.
    with (output/'.batch.lock').open('a+b') as stream:
        stream.seek(0, 2)
        # Windows 下 msvcrt.locking 按字节区间加锁，文件为空时需先补 1 字节占位才能锁定第 0 字节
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
    """在独立子进程中运行单个处理阶段并将 stdout/stderr 合并写入 logfile。

    参数：
        command: 子进程命令行参数列表。
        cwd: 子进程工作目录。
        logfile: 阶段日志输出路径（每次覆盖）。
        timeout: 最长允许运行秒数，超时或中断时强制终止子进程树。
    """
    # Windows 下使用 CREATE_NO_WINDOW 抑制控制台黑框闪烁
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    with Path(logfile).open('wb') as log:
        process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=flags, env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            if process.poll() is None:
                if os.name == 'nt':
                    # Windows 下直接 process.kill() 可能遗留孙进程（如 asiExe.exe），
                    # 使用 taskkill /T /F 彻底结束整棵进程树，避免临时目录被占用无法清理
                    subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=flags, timeout=15, check=False)
                else:
                    process.kill()
                process.wait(timeout=15)
            raise
    if code:
        # 仅截取日志末尾 3000 字符，避免异常堆栈和 batch-summary.json 体积失控
        raise RuntimeError(f'Worker exited with code {code}: {Path(logfile).read_text(encoding="utf-8", errors="replace")[-3000:]}')


def review_for(source, relative, reviews):
    """查找模型对应的人工复核文件：优先匹配含相对目录的嵌套路径，其次回退到同名文件。"""
    nested = reviews / (relative.as_posix()+'.review.json')
    fallback = reviews / (source.name+'.review.json')
    return nested if nested.is_file() else fallback if fallback.is_file() else None


def other_review_source(source, source_hash, review, input_root):
    """排查共享 `data/reviews` 目录中的跨批次同名 STEP 碰撞。

    仅当同时满足以下条件时返回另一份真实源文件路径：
    1. 命中的复核文件直接位于共享目录 `data/reviews` 根目录（非子目录隔离）；
    2. 当前批次输入目录是 `data/raw` 的子目录；
    3. 复核文件记录的 `source_sha256` 与当前模型不一致，且在 `data/raw` 的其他子目录中
       确能找到内容哈希匹配的同名 STEP 文件。
    """
    raw = (ROOT/'data/raw').resolve()
    if (review is None or review.parent != (ROOT/'data/reviews').resolve()
            or not inside(input_root,raw) or input_root == raw):
        return None
    expected = json_read(review).get('source_sha256','').lower()
    if len(expected)!=64 or expected==source_hash:
        return None
    for path in raw.rglob(source.name):
        if (path.is_file() and not path.is_symlink() and inside(path.resolve(),raw)
                and not inside(path.resolve(),input_root) and sha256(path)==expected):
            return path
    return None


def pipeline_key(executable, pwsh):
    """计算整条识别/提取流水线的环境与代码指纹（SHA-256）。

    将所有参与识别的核心脚本、Python 解释器与版本、cadquery-ocp 版本、PowerShell 可执行文件
    以及 Analysis Situs 的 exe/dll/tcl 文件一并纳入哈希，确保任意算法或依赖升级后
    批处理缓存自动失效并重新计算，不会误复用过期结果。
    """
    code = {name: sha256(ROOT/'code'/name) for name in
            ('batch_step.py', 'analysis_situs_probe.ps1', 'extract_step.py', 'step_features.py', 'requirements.txt',
             'production_features.py', 'aagnet/bores.py', 'aagnet/compound.py', 'aagnet/refine.py',
             'aagnet/common.py', 'aagnet/edge_finishing.py')}
    runtime_files = [executable, *sorted(executable.parent.glob('*.dll')),
                     *sorted((executable.parent/'tcl').glob('*.tcl'))]
    payload = {'code': code, 'python': sys.version, 'python_exe': sha256(sys.executable),
               'ocp': importlib.metadata.version('cadquery-ocp'),
               'pwsh': sha256(pwsh),
               'asitus': {str(p.relative_to(executable.parent)): sha256(p) for p in runtime_files}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def process_model(source, work, review, executable, pwsh, timeout):
    """对单个 STEP 模型执行两阶段隔离处理并返回解析后的完整结果字典。

    阶段 1：调用 `analysis_situs_probe.ps1` 运行 Analysis Situs 候选面识别并导出 BREP/AAG。
    阶段 2：调用 `extract_step.py --no-auto-review --production-rules` 完成跨内核面映射、
           人工复核（如有）与生产几何规则应用。
    前置假设：work 为本次独占的临时工作目录。
    """
    candidate_dir = work/'recognition'
    # 外层超时比内层 PowerShell 超时多预留 15 秒，让探针脚本有机会自行清理并落盘日志；
    # 显式传入 -NonInteractive -ExecutionPolicy Bypass，避免 Windows PowerShell 5.1
    # 在加载带 Zone 标记或本地脚本时弹出交互式确认导致挂起超时。
    run_stage([pwsh, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
               '-File', str(ROOT/'code/analysis_situs_probe.ps1'),
               '-InputPath', str(source), '-Executable', str(executable),
               '-OutputDirectory', str(candidate_dir), '-ExportGeometry',
               '-TimeoutSeconds', str(timeout)], ROOT, work/'recognition.log', timeout+15)
    result = work/'features.json'
    command = [sys.executable, str(ROOT/'code/extract_step.py'), str(source),
               '--analysis-situs-result', str(candidate_dir/'result.json'),
               '--no-auto-review', '--production-rules', '--output', str(result)]
    if review is not None:
        command.extend(['--review', str(review)])
    run_stage(command, ROOT, work/'extraction.log', timeout)
    data = json_read(result)
    if not data['shape_valid'] or 'manufacturing' not in data:
        raise ValueError('Worker did not produce valid associated geometry')
    if 'geometry_rules' not in data['manufacturing']:
        raise ValueError('Production geometry rules did not run')
    return data


def owned_output(path, input_root, relative):
    """检查目标 JSON 是否不存在，或确属当前批处理工具与同一输入源产出，防止误删/覆盖外部文件。"""
    if not path.exists():
        return True
    try:
        batch = json_read(path).get('batch', {})
        return batch.get('schema') == SCHEMA and batch.get('input_root') == str(input_root) and batch.get('relative_source') == relative
    except (OSError, ValueError):
        return False


def model_summary(data):
    """从单模型结果字典中提炼批次汇总所需的精简统计字段。"""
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
    """执行批处理主循环，返回最终写入 `batch-summary.json` 的清单字典。

    参数：
        input_dir: 待处理 STEP 模型根目录。
        output_dir: 批处理输出目录（不得为 input_dir 或其父目录）。
        executable: Analysis Situs 可执行文件路径。
        pwsh: PowerShell 可执行文件路径。
        reviews: 人工复核目录，默认 `data/reviews`。
        recursive: 是否递归扫描子目录。
        force: 忽略指纹缓存强制重跑全部选中模型（与 retry_failed 互斥）。
        retry_failed: 仅重跑上次状态为 failed/processing 的模型。
        timeout: 单阶段超时秒数（1～86400）。
        keep_debug: 是否将临时工作目录的日志与导出件复制到 `<output_dir>/.debug/`。
        worker: 单模型执行回调，默认 `process_model`（测试中可注入替身）。
        engine_key: 可选覆盖流水线指纹（测试用）。
        only: 仅处理指定的相对路径文件名列表。
    """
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
                    other = other_review_source(source,source_hash,review,input_root)
                    if other is not None and not prior.get('review_file'):
                        entry['review_not_applied'] = {'reason':'different_source_sha256',
                            'review_file':str(review), 'matching_source':str(other)}
                        print(f'[{index}/{len(files)}] REVIEW belongs to {other}, skipped for {relative}', flush=True)
                        review = None
                    # 组合源文件、流水线版本与人工复核文件三方哈希作为幂等缓存指纹
                    review_hash = sha256(review) if review else None
                    fingerprint = hashlib.sha256(json.dumps([source_hash, engine, review_hash]).encode()).hexdigest()
                    entry.update(source_sha256=source_hash, processing_key=fingerprint,
                                 review_file=str(review) if review else None)
                    can_replace = owned_output(destination, input_root, relative)
                    if not can_replace:
                        raise ValueError(f'Refusing to overwrite an unrelated file: {destination}')
                    # 同时校验上次指纹匹配且磁盘产物未被外部改动，才允许安全跳过
                    if (not force and prior.get('state') == 'success' and prior.get('processing_key') == fingerprint
                            and destination.is_file() and sha256(destination) == prior.get('output_sha256')):
                        entry.update(state='success', outcome='skipped', output_sha256=prior['output_sha256'],
                                     summary=prior['summary'])
                        print(f'[{index}/{len(files)}] SKIP {relative}', flush=True)
                        continue
                    # 启动子进程前先落盘 processing 状态：若中途被强杀，下次 --retry-failed 会自动重跑该模型
                    save()  # interruption here will cause a retry on the next run
                    print(f'[{index}/{len(files)}] RUN {relative}', flush=True)
                    with tempfile.TemporaryDirectory(prefix='cdcy-batch-') as temporary:
                        work = Path(temporary)
                        try:
                            data = worker(source, work, review, Path(executable), pwsh, timeout)
                            # 落盘前再次复核源文件与复核文件哈希，防止处理期间被外部修改导致图文不符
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
    """命令行入口：解析参数、执行批处理，并在存在失败模型时返回退出码 1。"""
    # Windows 控制台默认编码可能为 GBK，重配为 UTF-8 避免中文文件名打印报 UnicodeEncodeError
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

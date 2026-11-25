"""Admit and meter the single synthetic CUDA process alongside the last Chinese worker."""
import hashlib
import json
import math
import os
import pwd
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil


OUT = Path(__file__).resolve().parent
FFN = OUT.parent
PROJECT = FFN.parents[3]
CHINESE = PROJECT / 'reports/documentation/20261118/h_history_benchmark'
GATE = PROJECT / 'reports/documentation/20261118/vendorlink_market_training/execution/formal_gate.json'
DEPLOY = FFN / 'dispatch/cpu02'
GIB = 1 << 30
PYTHON = '/home/yongpeng/miniconda3/envs/py310/bin/python'


def now():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def read(path):
    return json.loads(path.read_bytes())


def save(name, value):
    with (OUT / name).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert sys.executable == PYTHON
    sources = DEPLOY / 'evidence/sources.json'
    assert sha(sources) == '71acb165c5e4d92f4eab7d50cb25fdf7a300c2a7f78e621c31050601050b358f'
    items = read(sources)['sources']
    for entry in items:
        path = DEPLOY / 'scripts' / entry['name']
        assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256'], entry['name']
    cpu_helper = FFN / 'cpu01/qualify_cpu.py'
    assert sha(cpu_helper) == 'df7686d2fbdbc404e957aa2daaf3aa4379849720c6145bdab6eb95e2fe798489'
    chinese_gate = CHINESE / 'formal_gate.json'
    assert sha(chinese_gate) == '4fd8bd8ecd9b3dad90d6b03cff86f60b53335b82aa8ac51b528f2619c97767fa'
    limits = read(chinese_gate)['limits']
    state_path = CHINESE / 'campaign/dispatch.json'
    state = read(state_path)
    assert len(state['active']) == 1 and len(state['successful_tasks']) == 53 and not state['pending']
    worker = next(iter(state['active'].values()))
    other = psutil.Process(worker['pid'])
    def same_worker():
        return (other.is_running() and other.username() == worker['owner'] == pwd.getpwuid(os.getuid()).pw_name
                and other.cmdline() == worker['command'] and other.cwd() == worker['cwd']
                and Path('/proc/sys/kernel/random/boot_id').read_text().strip() == worker['boot_id']
                and int(Path(f'/proc/{other.pid}/stat').read_text().rsplit(') ', 1)[1].split()[19]) == worker['start_ticks'])
    assert same_worker()
    assert worker['reserved_bytes'] == limits['process_gpu_bytes']
    sys.path.insert(0, str(DEPLOY / 'scripts'))
    from step28_formal_queue import GpuMemory
    meter = GpuMemory()
    cores = sorted(set(os.sched_getaffinity(0)) - set(other.cpu_affinity()))
    assert cores
    os.sched_setaffinity(0, {cores[-1]})
    first = meter.snapshot()
    assert set(first['processes']) == {other.pid}
    chinese_margin = max(0, worker['reserved_bytes'] - first['processes'][other.pid])
    assert first['free'] - chinese_margin >= 8 * GIB
    ram = psutil.virtual_memory().available
    disk = shutil.disk_usage(OUT).free
    assert ram >= limits['free_ram_bytes'] + 12 * GIB and disk >= limits['save_reserve_bytes'] + 4 * GIB
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (DEPLOY / 'scripts', FFN / 'cpu01'))),
               CUDA_VISIBLE_DEVICES='0', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    save('admission.json', dict(observed=now(), chinese_success=53, chinese_pending=0, chinese_worker=worker['task_id'],
         chinese_pid=other.pid, chinese_start_ticks=worker['start_ticks'], chinese_identity_verified=True,
         chinese_gpu_reserved=worker['reserved_bytes'], chinese_unrealized_gpu=chinese_margin, initial_gpu=first,
         available_ram=ram, free_disk=disk, cpu_affinity=[cores[-1]], source_manifest_sha256=sha(sources),
         source_count=len(items), cpu_helper_sha256=sha(cpu_helper), binding_gate_sha256=sha(GATE),
         qualifier_sha256=sha(OUT / 'qualify_gpu.py'), runner_sha256=sha(Path(__file__)),
         pid_cap=8*GIB, allocator_cap=7*GIB, rss_cap=12*GIB, cumulative_gpu_cap_seconds=3600))
    start, started = time.monotonic(), now()
    peak = rss = samples = min_free = 0
    reason = None
    with (OUT / 'console.txt').open('x') as log:
        p = subprocess.Popen([PYTHON, '-B', '-u', str(OUT / 'qualify_gpu.py'), str(GATE), str(OUT / 'result.json')],
                             cwd=OUT, env=env, stdout=log, stderr=subprocess.STDOUT)
        observer = psutil.Process(p.pid)
        try:
            while p.poll() is None:
                snap = meter.snapshot()
                used = snap['processes'].get(p.pid, 0)
                samples += int(used > 0)
                peak = max(peak, used)
                min_free = snap['free'] if min_free == 0 else min(min_free, snap['free'])
                rss = max(rss, observer.memory_info().rss)
                promised = max(0, worker['reserved_bytes'] - snap['processes'].get(other.pid, 0))
                if (used > 8*GIB or rss > 12*GIB or snap['free'] < promised
                        or set(snap['processes']) - {p.pid, other.pid} or time.monotonic() - start > 3595):
                    raise RuntimeError('GPU/RAM/co-tenancy/time envelope reached')
                time.sleep(.15)
        except BaseException as error:
            reason = repr(error)
            if p.poll() is None:
                p.kill()
        finally:
            p.wait()
    elapsed = time.monotonic() - start
    post = meter.snapshot()
    meter.close()
    technical = OUT / 'result.json'
    passed = (reason is None and p.returncode == 0 and peak > 0 and p.pid not in post['processes']
              and technical.exists() and read(technical).get('status') == 'PASS')
    after = read(state_path)
    save('runtime.json', dict(started=started, ended=now(), elapsed_seconds=elapsed,
         charged_gpu_seconds=math.ceil(elapsed), pid=p.pid, exit_code=p.returncode,
         stopped_reason=reason, status='PASS' if passed else 'FAIL', nvml_positive_samples=samples,
         interval_seconds=.15, peak_pid_gpu_bytes=peak, peak_rss_bytes=rss,
         minimum_device_free_bytes=min_free, after_gpu=post, probe_gpu_released=p.pid not in post['processes'],
         concurrent_chinese_worker_still_matches=(other.is_running() and same_worker()),
         chinese_success_after=len(after['successful_tasks']), chinese_failures_after=len(after['failures']),
         result_sha256=sha(technical) if technical.exists() else None))
    print(json.dumps(read(OUT / 'runtime.json')), flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())

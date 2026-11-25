"""Release the staged FIT12 gate after the Chinese batch has settled."""
import argparse
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime

import psutil

from step30_evolution_control import kernel_identity, resource_observation
from step30_evolution_io import PYTHON, read, record, sha, verify, write
from step35_market_queue import OomHandoff, campaign


def timestamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def live(row):
    try:
        p = psutil.Process(row['pid'])
        return (p.status() != psutil.STATUS_ZOMBIE and p.username() == row['owner']
                and kernel_identity(p.pid) == {k: row[k] for k in ('start_ticks', 'boot_id')}
                and p.cmdline() == row['command'] and p.cwd() == row['cwd'])
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False


def predecessor(g):
    path = verify(g['predecessor_gate'])
    pred = read(path)
    parent = read(verify(g['predecessor_controller']))
    root = path.parent/'campaign'
    if (pred['experiment'] != 'chinese_trial3_six' or Path(pred['campaign']) != root
            or parent['protocol'] != pred['experiment'] or str(path) not in parent['command']
            or Path(parent['cwd']) != Path(pred['workspace'])):
        raise ValueError('Wrong predecessor batch or controller')
    if (root/'failure.json').exists():
        raise RuntimeError('Chinese batch has a terminal failure')
    running = live(parent)
    if not (root/'completion.json').is_file():
        if not running:
            raise RuntimeError('Chinese controller exited without completion')
        return dict(status='WAIT_CHINESE_BATCH', controller=parent['pid'])
    if running:
        return dict(status='WAIT_CHINESE_RELEASE', controller=parent['pid'])
    for proc in psutil.process_iter(['username', 'status']):
        if proc.info['username'] == parent['owner'] and proc.info['status'] != psutil.STATUS_ZOMBIE:
            try:
                if str(path) in proc.cmdline():
                    return dict(status='WAIT_CHINESE_RELEASE', pid=proc.pid)
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                continue
    final = read(root/'completion.json')
    train = read(root/'training_complete.json')
    dispatch = read(root/'dispatch.json')
    ids = {r['id'] for r in pred['runs']}
    if (final['status'] != 'ALL_FORMAL_ACTIONS_COMPLETE' or final['sources'] != pred['sources']
            or len(ids) != 54 or set(train['winners']) != ids or train['sources'] != pred['sources']
            or train['status'] != 'ALL_TRAINING_COMPLETE_EVALUATION_CLOSED'
            or dispatch['status'] != 'COMPLETE' or dispatch['active'] or dispatch['pending']
            or dispatch.get('failures') or dispatch.get('budget_stop') or dispatch.get('cleanup_errors')):
        raise ValueError('Incomplete Chinese batch or release')
    buckets = dict(training='training', generation='generation', confirmation='gpu', analysis='analysis', control='auxiliary')
    budget = read(root/'budget.json')
    expected = {buckets[k]: v for k, v in pred['budget_seconds'].items()}
    if (budget['caps'] != expected or set(budget['used_seconds']) != set(expected)
            or not all(0 <= budget['used_seconds'][k] <= v for k, v in expected.items())
            or (budget['events'][-1]['operation'], budget['events'][-1]['success'])
            != ('controller_setup_or_handoff', True)):
        raise ValueError('Chinese final accounting is incomplete')
    for action in ('generation', 'confirmation', 'analysis'):
        receipt = read(root/action/'dispatch_receipt.json')
        charged = [e for e in budget['events'] if e['operation'] == action and e['bucket'] == buckets[action]]
        if (receipt['success'] is not True or receipt['released'] is not True or len(charged) != 1
                or charged[0]['success'] is not True or charged[0]['charged_seconds'] != math.ceil(receipt['seconds'])):
            raise ValueError('Missing successful released and charged Chinese action: '+action)
    return dict(status='CHINESE_COMPLETE_RELEASED', completion=record(root/'completion.json'),
                budget=record(root/'budget.json'), winners=len(ids))


def pair_resources(g):
    jobs = [dict(task_id='H_SEQ_s'+str(seed), seconds=0) for seed in (51, 52, 53)]
    limits = OomHandoff(jobs, 3).admission_limits(g['limits'])
    observed = resource_observation(g, Path(g['experiment_root']), True, limits=limits)
    cores = len(psutil.Process().cpu_affinity())
    return dict(ready=bool(observed['ready'] and cores >= 4), cores=cores,
                **{k:observed[k] for k in ('gpu_free', 'unreflected_commitments', 'ram_available',
                   'disk_free', 'experiment_bytes', 'hold', 'unknown_pids') if k in observed})


def wait_and_start(pending, expected_sha, *, observe=pair_resources, run=campaign, sleep=time.sleep):
    root = pending.parent
    final = root/'formal_gate.json'
    if pending != root/'gate.pending.json' or sha(pending) != expected_sha:
        raise ValueError('Incorrect pending gate')
    g = read(pending)
    script = verify(g['waiter'])
    if (Path(g['experiment_root']) != root or Path(g['campaign']) != root/'campaign'
            or Path(g['workspace']) != root/'workspace' or script != root/'workspace/scripts/once_wait.py'
            or script.is_symlink() or g['protocol'] != 'vendorlink-fit12-shared-ffn-staged'
            or g['training_authorized'] is not True or g['review_closed'] is not True):
        raise ValueError('Wrong staged gate, launcher or approval')
    if final.exists() or (root/'campaign').exists():
        raise FileExistsError('Already published or started')
    state = root/'wait'
    state.mkdir()  # Exclusive, including after interruption. Never take an old claim.
    active = 0.
    tick = time.monotonic()
    billed = False
    def bill(success):
        elapsed = active+time.monotonic()-tick
        write(root/'evidence/operation_wait.json', dict(operation='predecessor_and_resource_wait',
              success=success, actual_seconds=elapsed, charged_seconds=math.ceil(elapsed)))
    try:
        parent = psutil.Process()
        identity = dict(pid=parent.pid, owner=parent.username(), cwd=parent.cwd(), command=parent.cmdline(),
                        **kernel_identity(parent.pid))
        write(state/'controller.json', dict(identity=identity, armed=timestamp(), pending=record(pending)))
        while True:
            dep = predecessor(g)
            status = dep['status']
            resources = None
            if status == 'CHINESE_COMPLETE_RELEASED':
                try:
                    resources = observe(g)
                except (OSError, RuntimeError) as error:
                    resources = dict(ready=False, hold=repr(error))
                status = 'READY' if resources['ready'] else 'WAIT_RESOURCES'
            used = active+time.monotonic()-tick
            if math.ceil(used)+g['prior_seconds']['auxiliary']+120 >= g['caps']['auxiliary']:
                raise TimeoutError('Waiter auxiliary budget exhausted')
            write(state/'status.json', dict(status=status, observed=timestamp(), predecessor=dep,
                  resources=resources, active_seconds=used))
            if status == 'READY':
                break
            active += time.monotonic()-tick
            tick = None
            try:
                sleep(60)
            finally:
                tick = time.monotonic()
        if sha(pending) != expected_sha or (root/'campaign').exists():
            raise ValueError('Gate changed or campaign exists')
        verify(g['waiter'])
        bill(True)
        billed = True
        os.link(pending, final)  # Atomic publication, cannot replace an existing gate.
        write(state/'handoff.json', dict(observed=timestamp(), controller=identity, gate=record(final),
              predecessor=dep, resources=resources))
        # Same PID owns the reviewed queue. Its native first-update hook retires only once_wait.py.
        run(final)
    except BaseException as error:
        if not billed:
            bill(False)
        write(state/'failure.json', dict(observed=timestamp(), error=repr(error), published=final.exists(),
              automatic_restart=False))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pending-sha', required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve()
    if (sys.platform != 'linux' or Path(sys.executable).resolve() != Path(PYTHON).resolve()
            or Path.cwd() != here.parents[1] or here.parent.name != 'scripts' or here.name != 'once_wait.py'):
        raise RuntimeError('Run the isolated Linux py310 listener from its workspace')
    wait_and_start(here.parents[2]/'gate.pending.json', args.pending_sha)

"""One CPU, synthetic files only. Exercise the new wait and the native delete hook."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import psutil

import once_wait as w
from step30_evolution_control import Runner
from step30_evolution_io import read, record, write
from step35_market_accounting import MarketLedger


def reject(fn, error):
    try:
        fn()
    except error:
        return
    raise AssertionError('Expected '+error.__name__)


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and len(psutil.Process().cpu_affinity()) == 1
    passed = []
    with tempfile.TemporaryDirectory(prefix='ffn-wait-unit-') as tmp:
        base = Path(tmp)
        old = base/'chinese'
        src = old/'formal_gate.json'
        cr = old/'campaign'
        names = [f'test-{i}' for i in range(54)]
        costs = dict(training=800, generation=10, confirmation=10, analysis=10, control=90)
        pred = dict(experiment='chinese_trial3_six', workspace=str(old), campaign=str(cr),
                    sources=['synthetic'], runs=[dict(id=n) for n in names], budget_seconds=costs)
        write(src, pred)
        proc = subprocess.Popen([sys.executable,'-B','-c','import time; time.sleep(30)',str(src)], cwd=old)
        try:
            p = psutil.Process(proc.pid)
            row = dict(protocol=pred['experiment'], pid=p.pid, owner=p.username(), cwd=p.cwd(),
                       command=p.cmdline(), **w.kernel_identity(p.pid))
            write(cr/'controller.json', row)
            root = base/'english'
            script = root/'workspace/scripts/once_wait.py'
            script.parent.mkdir(parents=True)
            shutil.copyfile(w.__file__, script)
            g = dict(waiter=record(script), experiment_root=str(root), campaign=str(root/'campaign'),
                     workspace=str(root/'workspace'), protocol='vendorlink-fit12-shared-ffn-staged',
                     predecessor_gate=record(src), predecessor_controller=record(cr/'controller.json'),
                     training_authorized=True, review_closed=True, caps=dict(auxiliary=14400,training=367200,gpu=14400),
                     prior_seconds=dict(auxiliary=269,training=0,gpu=79))
            pending = root/'gate.pending.json'
            write(pending,g)
            digest = w.sha(pending)
            assert w.predecessor(g)['status'] == 'WAIT_CHINESE_BATCH'
            write(cr/'completion.json', dict(status='ALL_FORMAL_ACTIONS_COMPLETE',sources=pred['sources']))
            assert w.predecessor(g)['status'] == 'WAIT_CHINESE_RELEASE'
            passed.append('live predecessor and completed-but-live controller both wait')
            (cr/'completion.json').unlink()
            proc.terminate()
            proc.wait(timeout=5)
            reject(lambda:w.predecessor(g),RuntimeError)
            write(cr/'failure.json',dict(status='failed'))
            reject(lambda:w.predecessor(g),RuntimeError)
            (cr/'failure.json').unlink()
            passed.append('missing completion and terminal failure both block')
            def finish_chinese():
                write(cr/'completion.json',dict(status='ALL_FORMAL_ACTIONS_COMPLETE',sources=pred['sources']))
                write(cr/'training_complete.json',dict(status='ALL_TRAINING_COMPLETE_EVALUATION_CLOSED',
                      sources=pred['sources'],winners=dict.fromkeys(names,{})))
                write(cr/'dispatch.json',dict(status='COMPLETE',active=[],pending=[]))
                limits=dict(training=800,generation=10,gpu=10,analysis=10,auxiliary=90)
                events=[]
                for action,bucket in [('generation','generation'),('confirmation','gpu'),('analysis','analysis')]:
                    write(cr/action/'dispatch_receipt.json',dict(success=True,released=True,seconds=.2))
                    events.append(dict(operation=action,bucket=bucket,success=True,charged_seconds=1))
                events.append(dict(operation='controller_setup_or_handoff',success=True))
                write(cr/'budget.json',dict(caps=limits,used_seconds=dict.fromkeys(limits,1),events=events))
            finish_chinese()
            write(cr/'confirmation/dispatch_receipt.json',dict(success=True,released=False,seconds=.2))
            reject(lambda:w.predecessor(g),ValueError)
            finish_chinese()
            b=read(cr/'budget.json')
            b['events'].pop()
            write(cr/'budget.json',b)
            reject(lambda:w.predecessor(g),ValueError)
            finish_chinese()
            assert w.predecessor(g)['winners']==54
            passed.append('all 54 and three post receipts, accounting and final release')
            GiB=2**30
            limits=dict(free_gpu_bytes=5*GiB, free_ram_bytes=20*GiB, save_reserve_bytes=2*GiB)
            with patch.object(w,'resource_observation', return_value=dict(ready=True)) as observe:
                assert not w.pair_resources(dict(g,limits=limits))['ready']  # Only one CPU is allowed here.
                got=observe.call_args.kwargs['limits']
                assert [got[k] for k in limits]==[10*GiB,40*GiB,4*GiB]
            passed.append('native first-pair GPU, RAM, disk reservations and four-core guard')
            calls=[]
            statuses=[]
            def sample(_):
                calls.append('poll')
                if len(calls)==1:
                    raise RuntimeError('synthetic NVML unavailable')
                return dict(ready=len(calls)>2)
            def pause(_):
                assert not (root/'formal_gate.json').exists() and not (root/'campaign').exists()
                statuses.append(read(root/'wait/status.json')['status'])
                reject(lambda:w.wait_and_start(pending,digest),FileExistsError)
            def launched(gate):
                native=root/'campaign'
                native.mkdir()
                assert record(gate)['sha256']==digest and read(root/'wait/handoff.json')['resources']['ready']
                jr=native/'training/H_SEQ_s51/attempt-1'
                update=jr/'run/updates.jsonl'
                update.parent.mkdir(parents=True)
                runner=SimpleNamespace(allowed=g,root=native)
                active={0:dict(job=dict(action='train',target=jr))}
                for content in ('','{"optimizer_updates":','{"optimizer_updates":0,"total_updates":1}\n'):
                    update.write_text(content)
                    Runner.retire_waiter(runner,active)
                    assert script.exists() and not (native/'waiter_deleted.json').exists()
                update.write_text(json.dumps(dict(optimizer_updates=1,total_updates=1))+'\n')
                Runner.retire_waiter(runner,active)
                assert not script.exists() and read(native/'waiter_deleted.json')['total_updates']==1
                ledger=MarketLedger(native,g['prior_seconds'],269,[],caps=g['caps'])
                ledger.sync_external(force=True)
                assert ledger.used['auxiliary']==269+read(root/'evidence/operation_wait.json')['charged_seconds']
                calls.append('launch')
            w.wait_and_start(pending,digest,observe=sample,run=launched,sleep=pause)
            assert statuses==['WAIT_RESOURCES']*2 and calls==['poll']*3+['launch']
            passed.extend(['unavailable telemetry and insufficient resources withhold gate',
                           'exclusive claim and atomic, single handoff','native first-update deletion and one ledger charge'])
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
    print(json.dumps(dict(status='PASS', checks=passed, cuda_visible=False, affinity=psutil.Process().cpu_affinity(),
                          formal_training=False), indent=2))


if __name__=='__main__':
    main()

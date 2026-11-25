"""Assemble the pending FIT12 gate from verified Linux deployments; never start a job."""
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WS = ROOT/'workspace'
sys.path.insert(0, str(WS/'scripts'))
from step30_evolution_io import read, record, verify, write
from step35_ffn_stages import CAPS, PROTOCOL, validate_gate
from step35_market_worker import market_tasks


def pinned(path, expected):
    entry = record(path)
    if entry['sha256'] != expected:
        raise ValueError('Unexpected evidence: '+str(path))
    return entry


def prepare():
    base=ROOT.parent
    reports=base.parents[1]
    fixed=base/'dispatch/cpu02'
    gpu=base/'gpu01'
    cn=reports/'20261118/h_history_benchmark'
    old=reports/'20261118/vendorlink_market_training/execution/formal_gate.json'
    pending=ROOT/'gate.pending.json'
    if any(p.exists() for p in (pending,ROOT/'formal_gate.json',ROOT/'campaign',ROOT/'wait')):
        raise FileExistsError('This deployment was already prepared or used')
    manifest=pinned(fixed/'evidence/sources.json','71acb165c5e4d92f4eab7d50cb25fdf7a300c2a7f78e621c31050601050b358f')
    sources=[]
    for item in read(verify(manifest))['sources']:
        p=WS/'scripts'/item['name']
        src=pinned(p,item['sha256'])
        if src['bytes']!=item['bytes'] or src['sha256']!=record(fixed/'scripts'/item['name'])['sha256']:
            raise ValueError('Wrong deployed source')
        sources.append(src)
    if len({s['path'] for s in sources})!=18:
        raise ValueError('Expected the 18 qualified production sources')
    prev=read(verify(pinned(old,'7607f7cf20834a5fa4f9a34ebda0d92543537d33b87c704abf91d812b0555b1f')))
    tasks=pinned(fixed/'evidence/tasks.json','ca0baf06e737171598e10e82e177983759b70bffde50b84ee1351909b5e608f6')
    if read(verify(tasks))!=market_tasks(shared_ffn=True):
        raise ValueError('Unexpected task/configuration identities')
    cuda=pinned(gpu/'qualification.json','790dba6a7b16fbc332d01cfee9474898454c9ddc352d36db62327520cc93b72e')
    qual=read(verify(cuda))
    for item in qual['evidence'].values():
        verify(item)
    if qual['source_manifest']!=manifest:
        raise ValueError('GPU source manifest mismatch')
    wait_tests=[read(p) for p in sorted((ROOT/'evidence').glob('wait_cpu*.json'))]
    if not wait_tests or wait_tests[-1]['status']!='PASS' or wait_tests[-1]['waiter']!=record(WS/'scripts/once_wait.py'):
        raise ValueError('The tested listener is required')
    original_cpu=[base/'cpu01/evidence/runtime.json',base/'dispatch/cpu01/evidence/runtime.json',fixed/'evidence/runtime.json']
    cpu=sum(math.ceil(read(p)['elapsed_seconds']) for p in original_cpu)+sum(r['charged_seconds'] for r in wait_tests)
    limits=dict(prev['limits'])
    peak=read(gpu/'runtime.json')['peak_pid_gpu_bytes']
    limits['free_gpu_bytes']=max(5,math.ceil(1.2*peak/2**30))*2**30
    review=ROOT/'review/primary_disposition.zh.md'
    release=read(ROOT/'review/release.json')
    if release['disposition'] != record(review) or release['approved'] is not True:
        raise ValueError('Closed targeted review required')
    g=dict(protocol=PROTOCOL,training_authorized=True,review_closed=True,experiment_root=str(ROOT),
           workspace=str(WS),campaign=str(ROOT/'campaign'),caps=CAPS,limits=limits,
           authorization=record(ROOT/'authorization.zh.md'),scope=record(ROOT/'dispatch_scope.zh.md'),
           model_scope=record(ROOT/'model_scope.zh.md'),review=record(review),review_decision=record(ROOT/'review/release.json'),
           qualification=[record(base/'cpu01/evidence/result.json'),record(fixed/'evidence/result.json'),cuda,
                          record(gpu/'review/primary_disposition.zh.md'),record(ROOT/'evidence'/('wait_cpu'+str(len(wait_tests))+'.json'))],
           gpu_qualification=cuda,source_list=manifest,sources=sources,worker_entry=record(WS/'scripts/step35_market_worker.py'),
           tasks=tasks,vendorlink_reference=record(fixed/'reference.json'),historical=prev['historical'],
           manifest=prev['manifest'],model_binding=prev['model_binding'],other_gpu_commitments=[],
           allow_observed_foreign_gpu_processes=prev['allow_observed_foreign_gpu_processes'],
           prior_operation_ids=[],cpu_test_seconds=cpu,prior_seconds=dict(training=0,
               gpu=read(gpu/'runtime.json')['charged_gpu_seconds'],auxiliary=cpu),
           prior_test_receipts=[record(p) for p in original_cpu]+[record(gpu/'runtime.json')],
           confirmation_open=False,waiter=record(WS/'scripts/once_wait.py'),
           predecessor_gate=pinned(cn/'formal_gate.json','4fd8bd8ecd9b3dad90d6b03cff86f60b53335b82aa8ac51b528f2619c97767fa'),
           predecessor_controller=pinned(cn/'campaign/controller.json','7e2f26cbfaeae0f067897861664784d01d6cf18170517b853ae50fb3e67a67b3'))
    validate_gate(g,[verify(s) for s in sources],ROOT/'formal_gate.json')
    # Published only by once_wait after both live conditions hold.
    with pending.open('x',encoding='utf-8') as stream:
        json.dump(g,stream,ensure_ascii=False,indent=2)
        stream.write('\n')
    print(json.dumps(record(pending)))


if __name__=='__main__':
    started=time.monotonic()
    success=False
    try:
        prepare()
        success=True
    finally:
        elapsed=time.monotonic()-started
        write(ROOT/'evidence'/f'operation_prepare_{time.time_ns()}.json',dict(operation='assemble_pending_gate',
              success=success,actual_seconds=elapsed,charged_seconds=math.ceil(elapsed)))

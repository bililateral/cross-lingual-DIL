"""One-device qualification on authored stationery, through the candidate FIT12 entries."""
import argparse
from contextlib import contextmanager, ExitStack
import gc
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from qualify_cpu import digest, noop
from step29_vendorlink_data import Group, assignment, seed_for
from step29_vendorlink_methods import Memory, h_objective, h_pool
from step35_market_adapters import CAP, MarketH, restore_history
from step35_market_worker import market_tasks
import step35_vendorlink_account_evaluate as ev
import step35_vendorlink_account_run as run
from step35_vendorlink_account_io import pinned, record, write
from step35_vendorlink_account_policy import CELLS, DOMAINS


def fixture(root):
    manifest, rows, views = dict(files={}, counts={}), {}, {}
    for market, count in zip(DOMAINS, (19, 11, 11)):
        manifest['counts'][market] = dict(eligible_accounts=count)
        for role, width in (('fit', 12), ('dev', 2)):
            accounts = []
            for i in range(count):
                records = []
                for j in range(width):
                    uid = f'{market}-{i:02}-{j:02}'
                    if role == 'dev':
                        uid = 'q-' + uid
                    suffix = '.!' * 128 if role == 'fit' else ' blue'
                    records.append(dict(uid=uid, title=f'Notebook {i} {j}' + suffix,
                                        description=f'Synthetic book {j} {i}' + suffix))
                accounts.append(dict(account_uid=f'{market}-author-{i:02}', records=records))
            path = root / f'{market}-{role}.json'
            write(path, accounts)
            binding = record(path)
            manifest['files'][market + ':' + role] = binding
            views[market, role] = ev.load_role(binding, market, role, count)[1]
            if role == 'fit':
                rows[market] = accounts
    return manifest, rows, views


@contextmanager
def trace_route(model, group, kind, counts):
    """Count actual nonpadding input lengths and FFN calls on the autograd thread."""
    caller = threading.get_ident()
    lengths, routes = [], []

    def input_lengths(module, args, kwargs):
        lengths.extend(kwargs['attention_mask'].sum(1).tolist())

    def at_ffn(module, args):
        routes.append((model._active.get(), threading.get_ident() != caller))

    with ExitStack() as hooks:
        hooks.enter_context(model.encoder.register_forward_pre_hook(input_lengths, with_kwargs=True))
        hooks.enter_context(model.encoder.encoder.layer[-1].intermediate.dense.register_forward_pre_hook(at_ffn))
        yield
    records = sum(len(v.records) for v in group.views)
    assert len(lengths) == 2 * records and all(length == 256 for length in lengths)
    assert routes and all(market == group.domain for market, _ in routes)
    backward_calls = sum(other_thread for _, other_thread in routes)
    assert backward_calls > 0, (kind, group.domain, routes)
    bucket = counts.setdefault(kind, dict(calls=0, max_records=0, max_channels_at_256=0, recomputations_off_thread=0))
    bucket['calls'] += 1
    bucket['max_records'] = max(records, bucket['max_records'])
    bucket['max_channels_at_256'] = max(len(lengths), bucket['max_channels_at_256'])
    bucket['recomputations_off_thread'] += backward_calls


def isolated_gradient(model, memory, birth):
    entry = next(e for e in memory.entries if e['origin'] == 2)
    group, teacher = Group.from_dict(entry['group']), entry['teacher']
    assert group.domain == 'Dream' and teacher.device.type == 'cpu' and model.stage == 3
    params = {**model.shared_ffn_parameters(), **{'head.' + k: p for k, p in model.head.named_parameters()}}
    assert len(model.shared_ffn_parameters()) == 4
    model.zero_grad(set_to_none=True)
    model.train(not birth)
    seed = 837
    torch.manual_seed(seed)
    with model.routing(group.domain):
        table = model.h.table(model.records(group, noop))
        if birth:
            natural = assignment(group)
            delta = h_pool(table, natural) - h_pool(teacher.to(table), natural)
            loss = model.settings.beta * delta.square().mean()
        else:
            loss, _ = h_objective(table, group, seed_for(seed, 'regroup'), model.settings, history=True)
        reference = torch.autograd.grad(loss, list(params.values()))

    model.train()
    def dropout():
        return [(m.p if isinstance(m, torch.nn.Dropout) else m.dropout_prob) for m in model.encoder.modules()
                if isinstance(m, torch.nn.Dropout) or hasattr(m, 'dropout_prob')]
    before_dropout = dropout()
    before_cpu, before_cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
    if birth:
        model.backward_birth(group, teacher, noop)
        assert before_dropout == dropout() and any(p > 0 for p in before_dropout)
        assert torch.equal(before_cpu, torch.get_rng_state()) and torch.equal(before_cuda, torch.cuda.get_rng_state())
    else:
        model.backward_h(group, seed, history=True)
    shared = {id(p) for p in model.shared_ffn_parameters().values()}
    assert all(p.grad is None for p in model.encoder.parameters() if id(p) not in shared)
    evidence = {}
    for (name, p), ref in zip(params.items(), reference, strict=True):
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0 and ref.norm() > 0, name
        relative = float((p.grad - ref).norm() / ref.norm())
        assert relative < .001, (name, relative)
        evidence[name] = dict(gradient_norm=float(p.grad.norm()), relative_error=relative)
    return dict(market=group.domain, loss=float(loss.detach()), parameters=evidence,
                other_encoder_and_current_adapter_gradients_absent=True,
                restored_dropout_and_CPU_CUDA_RNG=True if birth else None)


def exercise(task, root, binding, manifest, rows, views):
    task = dict(task, epochs=1)
    method = task['method']
    identity = hashlib.sha256(('synthetic-cuda-ffn-' + method).encode()).hexdigest()
    folder = root / method
    native_score, native_save = ev.score_market, run.atomic_tensor
    native_init, native_label, native_birth = MarketH.__init__, MarketH.backward_h, MarketH.backward_birth
    live, scored, restored, traces, ffn_states, old_adapter = [], {}, {}, {}, {}, {}

    def capture(model, *args, **kwargs):
        native_init(model, *args, **kwargs)
        live.append(model)

    def label(model, group, step_seed, teacher=None, history=False, check=noop):
        with trace_route(model, group, 'old_label' if history else 'current', traces):
            return native_label(model, group, step_seed, teacher, history, check)

    def birth(model, group, teacher, check):
        with trace_route(model, group, 'birth', traces):
            return native_birth(model, group, teacher, check)

    def save(path, value, check, replace=False):
        native_save(path, value, check, replace)
        if path.stem not in ('stage0', 'stage1', 'stage2', 'stage3'):
            return
        model, stage = live[0], value['stage']
        mode = model.training
        for t, j in CELLS:
            if t == stage:
                market = DOMAINS[j - 1]
                values = native_score(model, market, views[market, 'dev'], views[market, 'fit'], noop)
                scored[stage, market] = tuple(digest([x]) for x in values)
        model.train(mode)
        if stage:
            ffn_states[stage] = {k: digest([p]) for k, p in model.shared_ffn_parameters().items()}
        if stage >= 2:
            old_adapter[stage] = digest(p for k, p in model.adapter_tensors().items() if '.Dream.' in k)

    with ExitStack() as stack:
        for obj, name, func in ((MarketH, '__init__', capture), (MarketH, 'backward_h', label),
                                (MarketH, 'backward_birth', birth), (run, 'atomic_tensor', save)):
            stack.enter_context(patch.object(obj, name, func))
        end = run.execute(run.make_model(binding, task, 'cuda:0'), rows.__getitem__, folder, task, identity, binding)
    model = live.pop()
    assert all(len({ffn_states[t][k] for t in (1, 2, 3)}) == 3 for k in ffn_states[1])
    assert old_adapter[2] == old_adapter[3]
    assert end['updates'] == traces['current']['calls'] == 12 and traces['old_label']['calls'] == 6
    assert traces.get('birth', {}).get('calls', 0) == (6 if method == 'H_full' else 0)
    assert all(b['max_records'] == 44 and b['max_channels_at_256'] == 88 for b in traces.values())
    payload = (folder / 'market_state_3.zip').read_bytes()
    sizes = end['history_bytes']
    assert set(sizes) == {'end_1','enter_2','end_2','enter_3','end_3'} and max(sizes.values()) <= CAP
    assert sizes['end_3'] == len(payload)
    memory = Memory(0, model.settings)
    restore_history(model, payload, identity, memory)
    with ZipFile(io.BytesIO(payload)) as archive:
        state = torch.load(io.BytesIO(archive.read('memory.pt')), map_location='cpu', weights_only=True)
        assert len(model.adapter_tensors()) == 32 and len(memory.entries) == len(state['entries']) == 6
        assert memory.rng.getstate() == state['rng'] and memory.seen == state['seen']
        for saved, entry in zip(state['entries'], memory.entries, strict=True):
            assert saved['group'] == entry['group'] and torch.equal(saved['teacher'], entry['teacher'])
    gradient = isolated_gradient(model, memory, method == 'H_full')
    del model, memory
    gc.collect()
    torch.cuda.empty_cache()

    def check_score(model, market, query, fit, check):
        values = native_score(model, market, query, fit, check)
        restored[model.stage, market] = tuple(digest([x]) for x in values)
        return values

    with patch.object(ev, 'score_market', check_score):
        result = ev.score(task, end, manifest, binding, folder / 'score', 'dev', noop,
                          model_factory=lambda b, t: run.make_model(b, t, 'cuda:0'))
    ev.validate_scores(result)
    assert len(restored) == 9 and restored == scored
    for t, j in CELLS:
        value = np.load(pinned(result['files'][f'{method}:R{t}{j}']), allow_pickle=False)
        assert digest([value]) == scored[t, DOMAINS[j - 1]][2]
    return (dict(updates=end['updates'], routes=traces, workload=end['workload'], history_bytes=sizes,
                 restored_groups=6, restored_adapter_tensors=32, restored_teacher_and_sampler=True,
                 FFN_updated_each_later_market=True, Dream_adapter_frozen_in_Agora=True,
                 identical_Q2_FIT12_scores_on_reload=result['cells'], isolated_old_gradient=gradient),
            (end['current_stream'], end['history_stream'], end['survivors']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('official_gate', type=Path)
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(7 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    binding = json.loads(args.official_gate.read_text())['model_binding']
    for source in binding['files']:
        pinned(source)
    reports, streams = {}, {}
    with tempfile.TemporaryDirectory(dir=args.result.parent, prefix='synthetic-') as temp:
        root = Path(temp)
        manifest, rows, views = fixture(root)
        for task in market_tasks(shared_ffn=True):
            if task['seed'] == 51 and task['method'] in ('H_ER', 'H_full'):
                name = task['method']
                print('Starting synthetic ' + name, flush=True)
                reports[name], streams[name] = exercise(task, root, binding, manifest, rows, views)
                print('Completed synthetic ' + name, flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    assert streams['H_ER'] == streams['H_full']
    torch.cuda.synchronize()
    write(args.result, dict(status='PASS', device=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
          cuda_version=torch.version.cuda, input='authored stationery only', accounts=[19, 11, 11], seed=51,
          replay_and_current_streams_and_survivors_equal=True, arms=reports,
          cuda_max_allocated=torch.cuda.max_memory_allocated(), cuda_max_reserved=torch.cuda.max_memory_reserved()))


if __name__ == '__main__':
    main()

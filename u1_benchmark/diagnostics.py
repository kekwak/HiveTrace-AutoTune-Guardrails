"""Opt-in hypothesis tests, isolated from benchmark timing and auto-tuning."""
import argparse
import hashlib
import os
from pathlib import Path
import time

from .core import digest, read, sha, write


def runtime_identity(value):
    from .v4_evidence import environment_identity
    return {'environment': environment_identity(value), 'gpu_uuid': value.get('gpu_uuid')}


def tensor_summary(value):
    import torch
    value = value.detach().contiguous()
    numeric = value.float()
    finite = torch.isfinite(numeric)
    valid = numeric[finite]
    return {'shape': list(value.shape), 'dtype': str(value.dtype).removeprefix('torch.'),
            'sha256': hashlib.sha256(value.view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
            'finite': bool(finite.all()), 'nonfinite_count': int((~finite).sum().item()),
            'min': float(valid.min().item()) if valid.numel() else None,
            'max': float(valid.max().item()) if valid.numel() else None,
            'norm': float(valid.double().norm().item()) if valid.numel() else None}


def memory_snapshot(torch):
    cuda = torch.cuda
    free, total = cuda.mem_get_info(0)
    stats = cuda.memory_stats(0)
    allocated, reserved = cuda.memory_allocated(0), cuda.memory_reserved(0)
    return {'allocated_bytes': allocated, 'reserved_bytes': reserved,
            'peak_allocated_bytes': cuda.max_memory_allocated(0),
            'peak_reserved_bytes': cuda.max_memory_reserved(0),
            'device_free_bytes': free, 'device_total_bytes': total,
            'reserved_unallocated_bytes': reserved - allocated,
            'inactive_split_bytes': stats.get('inactive_split_bytes.all.current'),
            'allocation_retries': stats.get('num_alloc_retries'), 'allocator_ooms': stats.get('num_ooms'),
            'fragmentation_is_proxy_not_proof': True}


def select_batch(rows, size, input_id=None):
    if type(size) is not int or size < 1 or size > len(rows):
        raise ValueError('Diagnostic batch size exceeds unique corpus inputs')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate diagnostic input IDs')
    ordered = sorted(rows, key=lambda r: (-r['index']['total_tokens'], r['id']))
    selected = next((r for r in ordered if r['id'] == input_id), None) if input_id is not None else ordered[0]
    if selected is None:
        raise ValueError('Selected input is not in the requested bucket')
    return [selected] + [r for r in ordered if r['id'] != selected['id']][:size - 1]


def oom_replay(adapter, rows, job, torch):
    from .messages import payload
    from .v4_planning import smoke_plans, materialize
    from .v4_worker import error_status
    batch = select_batch(rows, job['batch_size'], job.get('input_id'))
    # Replay the short preflight request before the selected suspect, without
    # accidentally issuing the suspect long request before the intervention.
    short = smoke_plans(rows, job['batch_size'], job['seed'])[0]
    groups = [materialize(short, rows), batch]
    payloads = [[payload(r) for r in group] for group in groups]
    adapter.prepare_batch_backend(payloads)
    steps = []
    for index, (group, values) in enumerate(zip(groups, payloads)):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(0)
        step = {'step': index, 'suspect': index == len(groups) - 1,
                'ids': [r['id'] for r in group], 'before': memory_snapshot(torch), 'status': 'passed'}
        try:
            if step['suspect'] and job['intervention'] == 'empty_cache':
                # No preparer, proof, synchronization, or other request between these calls.
                torch.cuda.empty_cache()
            adapter.request_batch(values)
            torch.cuda.synchronize()
        except Exception as error:
            step.update(status=error_status(error), error_type=type(error).__name__)
        step['after'] = memory_snapshot(torch)
        steps.append(step)
        if step['status'] != 'passed':
            break
    return {'status': 'passed', 'steps': steps, 'sequence_sha256': digest([[r['id'] for r in g] for g in groups]),
            'intervention': job['intervention']}


def rule_identity(rules):
    # Hook guards can retrace the same boundary. Preserve evidence that the
    # backend ran, but not timing, retrace counts or duplicate observations.
    def stable(record):
        return {key: bool(value) if key in ('compile_count', 'capture_count') else value
                for key, value in record.items() if key != 'capture_seconds'}

    result = stable(rules)
    if 'boundary' in rules:
        boundary = dict(rules['boundary'])
        boundary['observed'] = sorted({digest(stable(v)) for v in boundary.get('observed', [])})
        result['boundary'] = boundary
    return digest(result)


def passport(adapter):
    from .precision import validate_precision
    adapter.check_device()
    metadata = adapter.metadata
    backend = metadata.get('backend_actual')
    if not backend or not metadata.get('backend_proof'):
        raise ValueError('Observed backend evidence missing')
    rules = metadata.get('team_rules') or {}
    proof = metadata['backend_proof']
    return {'precision': validate_precision(metadata.get('precision')), 'backend_actual': backend,
            'attention': metadata.get('attention'),
            'dispatch_sha256': digest({key: proof.get(key) for key in
                                       ('kernels', 'runtime', 'sdpa_operators', 'compiled_sdpa_nodes')}),
            'team_rules_sha256': rule_identity(rules)}


def diagnostic_guards(adapter):
    """Guard late hook insertion in both numerical workers, never in latency."""
    from contextlib import nullcontext
    if 'u4' not in getattr(adapter, 'requested', ()):
        return nullcontext()
    from torch._dynamo import config
    return config.patch(skip_nnmodule_hook_guards=False)


def numerical_replay(adapter, rows, job):
    from .adapters import check_index
    from .messages import payload
    batch = select_batch(rows, job['batch_size'], job.get('input_id'))
    declaration = adapter.diagnostic_capabilities()
    boundaries_order = declaration.get('boundaries')
    if (declaration.get('version') != 1 or not isinstance(boundaries_order, list) or
            not boundaries_order or len(set(boundaries_order)) != len(boundaries_order)):
        raise ValueError('Adapter has not declared diagnostic boundaries')
    values = [payload(r) for r in batch]
    padded_length = max(r['index']['total_tokens'] for r in batch)
    stages = [('native_singleton', values[:1], None), ('padded_singleton', values[:1], padded_length),
              ('native_batch', values, None)] if job['variant'] == 'baseline' else [('candidate_batch', values, None)]
    adapter.prepare_batch_backend([values[:1], values] if job['variant'] == 'baseline' else [values])
    proof = adapter.prove_batch_backend(values)
    adapter.metadata['backend_proof'] = proof
    before = passport(adapter)
    records = []
    for name, group, padding in stages:
        result = adapter.diagnostic_request(group, pad_to=padding, instrument=job['instrument'])
        expected_rows = batch[:len(group)]
        if len(result['inputs']) != len(expected_rows):
            raise ValueError('Diagnostic input proof cardinality changed')
        for actual, row in zip(result['inputs'], expected_rows):
            check_index(actual, {key: row['index'][key] for key in actual})
        if passport(adapter) != before:
            raise ValueError('Diagnostic backend or precision changed')
        boundaries = result['boundaries']
        if job['instrument'] and (set(boundaries) != set(boundaries_order) or
                                  any(len(v) != 1 for v in boundaries.values())):
            raise ValueError('Declared numerical boundaries were bypassed or repeated')
        records.append({'stage': name, 'response_sha256': digest(result['responses']),
                        'selected_scores': result['responses'][0]['scores'],
                        'logits': result['logits'], 'boundaries': boundaries,
                        'selected_input': result['inputs'][0], 'inputs': result['inputs']})
    return {'status': 'passed', 'records': records, 'passport': before,
            'ids': [r['id'] for r in batch], 'instrument': job['instrument'],
            'boundary_order': boundaries_order}


def execute(job_path, *, adapter_factory=None, runtime_factory=None, torch_module=None):
    """Fresh child entry point; dependency injection keeps CPU tests torch-free."""
    from .v4_evidence import configure_gpu, check_requested_lock
    from .v4_config import verify_local_sources
    from .v4_adapters import load_adapter
    job = read(job_path)
    result = {'status': 'inconclusive', 'process_id': os.getpid(), 'normal_timing': False}
    adapter = None
    try:
        for key in ('config', 'inputs'):
            if sha(job[key + '_path']) != job[key + '_sha256']:
                raise ValueError('Private diagnostic inputs changed')
        cfg, rows = read(job['config_path']), read(job['inputs_path'])
        check_requested_lock(cfg)
        result['runtime'] = (runtime_factory or configure_gpu)(cfg['environment'])
        spec = cfg[job['variant']]
        verify_local_sources(spec)
        adapter = (adapter_factory or load_adapter)(spec, Path(job_path).parent / (job['name'] + '.assets'))
        if job['diagnose'] == 'oom':
            if torch_module is None:
                import torch as torch_module
            result.update(oom_replay(adapter, rows, job, torch_module))
        else:
            with diagnostic_guards(adapter):
                result.update(numerical_replay(adapter, rows, job))
    except Exception as error:
        result.update(status='inconclusive', error_type=type(error).__name__)
    finally:
        if adapter is not None:
            try:
                adapter.close()
            except Exception as error:
                result.update(status='inconclusive', error_type=type(error).__name__)
        write(job['result_path'], result)
    return result


def compare_oom(results):
    if len(results) != 2:
        return {'status': 'inconclusive', 'hypothesis': 'replay_not_comparable'}
    control, cleared = results
    valid = (all(r.get('status') == 'passed' for r in results) and
             control.get('sequence_sha256') == cleared.get('sequence_sha256') and
             control.get('process_id') != cleared.get('process_id') and
             runtime_identity(control.get('runtime', {})) == runtime_identity(cleared.get('runtime', {})))
    if not valid:
        return {'status': 'inconclusive', 'hypothesis': 'replay_not_comparable'}
    a, b = control['steps'], cleared['steps']
    if not a or not b or not a[-1]['suspect'] or not b[-1]['suspect']:
        hypothesis = 'failure_before_suspect'
    elif a[-1]['status'] == 'oom' and b[-1]['status'] == 'passed':
        hypothesis = 'allocator_state_sensitive'
    elif a[-1]['status'] == b[-1]['status'] == 'oom':
        hypothesis = 'capacity_or_live_allocation_pressure'
    elif a[-1]['status'] == b[-1]['status'] == 'passed':
        hypothesis = 'oom_not_reproduced'
    else:
        hypothesis = 'inconsistent_replay'
    return {'status': 'passed' if hypothesis not in ('failure_before_suspect', 'inconsistent_replay') else 'inconclusive',
            'hypothesis': hypothesis, 'causal_proof': False}


def compare_numerical(results):
    if len(results) != 4 or any(r.get('status') != 'passed' for r in results):
        return {'status': 'inconclusive', 'reason': 'incomplete_replay'}
    native, candidate, native_hooked, candidate_hooked = results
    if len({r.get('process_id') for r in results}) != 4 or any(
            runtime_identity(r.get('runtime', {})) != runtime_identity(native.get('runtime', {})) for r in results):
        return {'status': 'inconclusive', 'reason': 'process_or_environment_mismatch'}
    for quiet, hooked in ((native, native_hooked), (candidate, candidate_hooked)):
        if quiet['passport'] != hooked['passport'] or quiet['ids'] != hooked['ids']:
            return {'status': 'inconclusive', 'reason': 'instrumentation_changed_execution'}
        if [{k: r[k] for k in ('stage', 'response_sha256', 'logits', 'inputs')} for r in quiet['records']] != [
                {k: r[k] for k in ('stage', 'response_sha256', 'logits', 'inputs')} for r in hooked['records']]:
            return {'status': 'inconclusive', 'reason': 'instrumentation_changed_outputs'}
    if native['ids'] != candidate['ids']:
        return {'status': 'inconclusive', 'reason': 'different_candidate_batch'}
    if any(r['boundary_order'] != native['boundary_order'] for r in results):
        return {'status': 'inconclusive', 'reason': 'boundary_contract_changed'}
    if native['records'][-1]['inputs'] != candidate['records'][0]['inputs']:
        return {'status': 'inconclusive', 'reason': 'candidate_input_changed'}
    records = native['records'] + candidate['records']
    instrumented = native_hooked['records'] + candidate_hooked['records']
    deltas = []
    for i, (left, right) in enumerate(zip(records, records[1:])):
        if left['selected_input'] != right['selected_input']:
            return {'status': 'inconclusive', 'reason': 'selected_valid_input_changed'}
        a, b = left['selected_scores'], right['selected_scores']
        if set(a) != set(b):
            return {'status': 'inconclusive', 'reason': 'score_schema_changed'}
        changes = [{'boundary_index': j, 'changed': instrumented[i]['boundaries'][role] !=
                    instrumented[i + 1]['boundaries'][role]} for j, role in enumerate(native['boundary_order'])]
        deltas.append({'from': left['stage'], 'to': right['stage'], 'boundaries': changes,
                       'first_observed_difference': next((v['boundary_index'] for v in changes if v['changed']), None),
                       'max_abs_score_delta': max((abs(a[k] - b[k]) for k in a), default=0)})
    return {'status': 'passed', 'comparisons': deltas, 'causal_proof': False,
            'hypothesis': 'padding_batch_candidate_localization_only'}


def public_run(result):
    """No adapter-controlled strings, scores, metadata or tensor values escape."""
    value = {'status': 'passed' if result.get('status') == 'passed' else 'inconclusive',
             'evidence_sha256': digest(result),
             'runtime_identity_sha256': digest(runtime_identity(result.get('runtime', {})))}
    if type(result.get('process_id')) is int:
        value['process_id'] = result['process_id']
    value['records'] = []
    for record in result.get('records', []):
        stage = record.get('stage')
        if stage not in ('native_singleton', 'padded_singleton', 'native_batch', 'candidate_batch'):
            continue
        value['records'].append({'stage': stage, 'response_sha256': digest(record.get('response_sha256')),
                                 'valid_input_sha256': digest(record.get('selected_input')),
                                 'boundary_summaries': [digest(record.get('boundaries', {}).get(role))
                                                       for role in result.get('boundary_order', [])]})
    value['steps'] = []
    memory_fields = ('allocated_bytes', 'reserved_bytes', 'peak_allocated_bytes', 'peak_reserved_bytes',
                     'device_free_bytes', 'device_total_bytes', 'reserved_unallocated_bytes',
                     'inactive_split_bytes', 'allocation_retries', 'allocator_ooms')
    for step in result.get('steps', []):
        safe = {'suspect': step.get('suspect') is True, 'ids_sha256': digest(step.get('ids')),
                'status': step.get('status') if step.get('status') in ('passed', 'oom', 'failed', 'unsupported', 'timeout')
                else 'inconclusive'}
        for phase in ('before', 'after'):
            memory = step.get(phase, {})
            safe[phase] = {k: memory[k] for k in memory_fields if type(memory.get(k)) is int}
        value['steps'].append(safe)
    return value


def run(config, output, *, diagnose, bucket, batch_size, input_id=None, launcher=None):
    from .v4_config import validate_config
    from .v4_data import load_speed
    from .process import invoke
    cfg = validate_config(config)
    if diagnose not in ('oom', 'numerical') or bucket not in cfg['buckets']:
        raise ValueError('Explicit diagnostic mode and configured bucket required')
    if diagnose == 'numerical' and ('candidate' not in cfg or cfg['baseline']['execution'].get('rules')):
        raise ValueError('Numerical replay requires native baseline and candidate')
    source = cfg['data']
    data, _ = load_speed(source['path'], cfg['baseline'], cfg['buckets'], 'smoke', True, source['manifest_sha256'])
    rows = data[bucket]
    batch = select_batch(rows, batch_size, input_id)
    directory = Path(output).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    private = directory / '.private'
    private.mkdir(mode=0o700)
    write(private / 'config.json', cfg)
    write(private / 'inputs.json', rows)
    variants = [('control', 'baseline', False, 'none'), ('empty-cache', 'baseline', False, 'empty_cache')] if diagnose == 'oom' else [
        ('native', 'baseline', False, 'none'), ('candidate', 'candidate', False, 'none'),
        ('native-instrumented', 'baseline', True, 'none'), ('candidate-instrumented', 'candidate', True, 'none')]
    deadline = time.monotonic() + cfg['timeout_seconds']
    results = []
    for name, variant, instrument, intervention in variants:
        job = {'name': name, 'diagnose': diagnose, 'variant': variant, 'instrument': instrument,
               'intervention': intervention, 'bucket': bucket, 'batch_size': batch_size,
               'input_id': batch[0]['id'], 'seed': cfg['seed'], 'result_path': str(private / (name + '.result.json'))}
        for key, path in (('config', private / 'config.json'), ('inputs', private / 'inputs.json')):
            job.update({key + '_path': str(path), key + '_sha256': sha(path)})
        job_path = private / (name + '.job.json')
        write(job_path, job)
        try:
            from .v4_evidence import check_requested_lock
            check_requested_lock(cfg)
            (launcher or invoke)([Path(cfg['environment']) / 'venv/bin/python', '-B', '-m',
                                  'u1_benchmark.diagnostics', '--job', job_path], private / (name + '.log'),
                                 deadline - time.monotonic())
            result = read(job['result_path'])
        except Exception as error:
            result = {'status': 'inconclusive', 'error_type': type(error).__name__}
        results.append(result)
    conclusion = compare_oom(results) if diagnose == 'oom' else compare_numerical(results)
    report = {'diagnostic_version': 1, 'diagnose': diagnose, 'bucket_sha256': digest(bucket), 'batch_size': batch_size,
              'input_id_sha256': digest(batch[0]['id']), 'normal_timing': False, 'automatic_adjustments': False,
              'runs': [public_run(result) for result in results], **conclusion}
    write(directory / 'diagnostics.json', report)
    write(directory / 'status.json', {k: report[k] for k in ('status', 'diagnose', 'normal_timing')})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    execute(parser.parse_args().job)

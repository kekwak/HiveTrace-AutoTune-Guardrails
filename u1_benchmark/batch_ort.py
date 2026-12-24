"""Batched IOBinding around the pinned export and metadata-cpu-v1 validators."""
import hashlib
import json
from pathlib import Path

from .core import write


def load_artifact(adapter):
    """Keep a verified private graph alive for every session of this adapter."""
    manifest = adapter.spec['execution'].get('onnx_artifact')
    if manifest is None or getattr(adapter, '_ort_artifact_context', None) is not None:
        return
    from .onnx_artifact import verified_copy
    from .v4_privacy import public_onnx
    public = public_onnx(manifest)
    context = verified_copy(manifest, adapter.spec, [1])
    path = context.__enter__()
    adapter._ort_artifact_context = context
    adapter._ort_artifact_path = Path(path)
    adapter.metadata.setdefault('ort', {})['onnx_artifact'] = public


def close_artifact(adapter):
    context = getattr(adapter, '_ort_artifact_context', None)
    if context is not None:
        adapter._ort_artifact_context = None
        adapter._ort_artifact_path = None
        context.__exit__(None, None, None)


def placement_evidence(evidence, shapes, profile, *, external=False):
    """Project private graph node names out of public placement evidence."""
    from .core import digest
    evidence = dict(evidence, checked_shapes=[list(s) for s in sorted(shapes)])
    if external:
        evidence['cpu_events'] = [
            {**{k: event[k] for k in ('op', 'inputs', 'outputs', 'failures')},
             'node_sha256': digest(event['name'])} for event in evidence['cpu_events']]
    else:
        evidence['profile'] = profile.name
    return evidence


def _save_placement(root, graph, evidence):
    """Write one immutable, graph-bound proof per validation, outside latency."""
    from .core import digest, sha
    from .v4_report import verify_placement

    verify_placement(evidence, closed=True)
    document = {'inventory_sha256': digest(graph), 'placement': evidence}
    data = json.dumps(document, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()
    checksum = hashlib.sha256(data).hexdigest()
    path = root / 'ort-placement' / (checksum + '.json')
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        if sha(path) != checksum:
            raise ValueError('Existing ONNX proof differs from its digest')
    else:
        pending = path.with_suffix('.tmp')
        pending.write_bytes(data)
        pending.replace(path)
    return {'placement_sha256': checksum}


def record_placement(adapter, evidence, shapes, **settings):
    """Retain detailed eval evidence, not event histories in long-lived inference."""
    ort = dict(adapter.metadata.get('ort', {}))
    ort.update(settings, cpu_policy='metadata-cpu-v1', original_encoder_retained=True)
    if getattr(adapter, '_ort_inference', False):
        evidence = {k: evidence[k] for k in ('policy', 'passed', 'executed_providers')}
        ort.pop('placement_validations', None)
        ort['checked_shape_count'] = len(shapes)
        adapter.metadata.pop('batch_ort_checked_shapes', None)
    else:
        root = getattr(adapter, '_ort_evidence_root', None)
        check = evidence
        if root is not None:
            check = _save_placement(root, ort['onnx_artifact'], evidence)
            # Backend proofs are copied into every subsequent stage as well.
            evidence = {k: evidence[k] for k in ('policy', 'passed', 'executed_providers')}
        ort['placement_validations'] = ort.get('placement_validations', []) + [check]
        adapter.metadata['batch_ort_checked_shapes'] = [list(s) for s in sorted(shapes)]
    adapter.metadata.update(ort=ort, ort_evidence=evidence, ort_profile_active_during_latency=False)


def inference_proof(adapter):
    return {'runtime': 'ort', 'providers': adapter.metadata['ort_evidence'],
            'checked_shape_count': len(adapter._ort_shapes), 'profile_active_during_latency': False}


def check_session_shapes(session, shapes, output_name, width):
    """Reject an incompatible external graph before handing ORT output pointers."""
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if ({v.name for v in inputs} != {'input_ids', 'attention_mask'} or len(inputs) != 2
            or len(outputs) != 1 or outputs[0].name != output_name
            or any(v.type != 'tensor(int64)' or len(v.shape) != 2 for v in inputs)
            or outputs[0].type != 'tensor(float)' or outputs[0].shape[-1:] != [width]):
        raise ValueError('External ORT input/output contract differs from native model')
    for shape in shapes:
        expected = (*shape, width) if output_name == 'hidden' else (shape[0], width)
        if (len(outputs[0].shape) != len(expected) or any(
                isinstance(d, int) and d != n
                for value, wanted in [(v, shape) for v in inputs] + [(outputs[0], expected)]
                for d, n in zip(value.shape, wanted))):
            raise ValueError('External ORT graph does not support actual batch shape')


def read_profile(session, *, external=False):
    profile = Path(session.end_profiling())
    try:
        return profile, json.loads(profile.read_text())
    finally:
        if external:
            profile.unlink(missing_ok=True)


def binding_forward(session, encoder, allowed_shapes, checked):
    """Keep input/output allocations alive until ORT has finished using their pointers."""
    def forward(input_ids=None, attention_mask=None, **kwargs):
        import numpy as np
        import torch
        from transformers.modeling_outputs import BaseModelOutput
        from .batch_adapters import UnsupportedBatch
        if any(v is not None for v in kwargs.values()):
            raise UnsupportedBatch("Unexpected ORT encoder arguments")
        if input_ids is None or attention_mask is None:
            raise UnsupportedBatch("ORT requires explicit IDs and masks")
        shape = tuple(input_ids.shape)
        if (len(shape) != 2 or shape[0] < 1 or not 0 < shape[1] <= 512 or
                tuple(attention_mask.shape) != shape):
            raise UnsupportedBatch("Invalid ORT batch shape")
        if any(t.dtype != torch.int64 or t.device.type != "cuda" or t.device.index != 0
               for t in (input_ids, attention_mask)):
            raise UnsupportedBatch("ORT inputs must be int64 on CUDA 0")
        if checked() and shape not in allowed_shapes:
            raise UnsupportedBatch("Unvalidated ORT batch shape: " + str(shape))
        binding = session.io_binding()
        kept = {"input_ids": input_ids.contiguous(), "attention_mask": attention_mask.contiguous()}
        for name, tensor in kept.items():
            binding.bind_input(name, "cuda", 0, np.int64, tuple(tensor.shape), tensor.data_ptr())
        hidden = torch.empty((*shape, encoder.config.hidden_size), dtype=torch.float32, device=input_ids.device)
        binding.bind_output("hidden", "cuda", 0, np.float32, tuple(hidden.shape), hidden.data_ptr())
        binding.synchronize_inputs()
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        return BaseModelOutput(last_hidden_state=hidden)
    return forward


def prepare(wrapper, batches):
    import onnx
    import onnxruntime as ort
    import torch
    from followup import onnx_service
    from followup.team_smoke import preload_ort
    from .batch_adapters import UnsupportedBatch

    a = wrapper.legacy
    ready = getattr(a, "batch_ort_ready", False)
    old_shapes = set(a.service_checked_shapes) if ready else set()
    if ready:
        batches = [b for b in batches if tuple(a.prepare([wrapper.adapter.legacy_text(t) for t in b])[
            "input_ids"].shape) not in old_shapes]
        if not batches:
            return
    if hasattr(a, "restore_encoder") and not ready:
        raise UnsupportedBatch("Batch ORT requires an unpatched encoder")
    directory = Path(wrapper.directory)
    directory.mkdir(parents=True, exist_ok=True)
    preload_ort(directory)
    original = a.batch_ort_original_forward if ready else a.model.encoder.forward
    old_texts = onnx_service.VALIDATION_TEXTS
    session = None
    try:
        if not ready:
            # Reuse the existing dynamic-axis export, graph inventory and dataflow proof.
            onnx_service.VALIDATION_TEXTS = [wrapper.adapter.legacy_text(batches[0][0])]
            onnx_service.install(a, directory)
            a.batch_ort_original_forward = original
            session = a.ort_session
        else:
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.enable_profiling = True
            options.profile_file_prefix = str(directory / "ort-batch-shapes")
            options.optimized_model_filepath = str(directory / "encoder.optimized.onnx")
            a.model.encoder.forward = original
            a.ort_session = None
            session = ort.InferenceSession(str(directory / "encoder.onnx"), sess_options=options,
                providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}), "CPUExecutionProvider"])
            proof = onnx_service.prove_metadata_nodes(onnx.load(options.optimized_model_filepath,
                                                               load_external_data=False).graph)
            a.service_proven_names = {r["name"] for r in proof["proven"]}
            write(directory / "metadata_dataflow.json", proof)
        session.disable_fallback()
        a.model.encoder.forward = binding_forward(session, a.model.encoder, set(), lambda: False)
        wrapper._backend_installed = True
        shapes = set()

        def capture(module, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            if ids is None:
                raise UnsupportedBatch("Cannot observe actual ORT encoder shape")
            shapes.add(tuple(ids.shape))

        handle = a.model.encoder.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            for batch in batches:
                wrapper.request_batch(batch)
            torch.cuda.synchronize()
        finally:
            handle.remove()
        profile = Path(session.end_profiling())
        session = None  # Profiling is ended; preserve the primary error on later failure.
        result = onnx_service.validate_events(json.loads(profile.read_text()), a.service_proven_names)
        result.update(profile=profile.name, checked_shapes=[list(s) for s in sorted(shapes)])
        write(directory / "batch-ort-providers.json", result)
        if not result["passed"] or not shapes:
            raise UnsupportedBatch("Batched ORT violates metadata-cpu-v1; see batch-ort-providers.json")
        validations = list(a.metadata.get("batch_ort_validations", [])) + [result]
        shapes.update(old_shapes)
        write(directory / "batch-ort-validations.json", validations)
        a.ort_session = None
        a.model.encoder.forward = original
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_profiling = False
        measured = ort.InferenceSession(str(directory / "encoder.onnx"), sess_options=options,
            providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}), "CPUExecutionProvider"])
        if "CUDAExecutionProvider" not in measured.get_providers():
            raise UnsupportedBatch("Measured ORT session has no CUDA provider")
        measured.disable_fallback()
        a.service_checked_shapes = shapes
        a.model.encoder.forward = binding_forward(measured, a.model.encoder, shapes, lambda: True)
        a.ort_session = measured
        a.ort_profile_checked = True
        a.batch_ort_ready = True
        a.metadata["ort_evidence"] = result
        a.metadata["batch_ort_validations"] = validations
        a.metadata["batch_ort_checked_shapes"] = [list(s) for s in sorted(shapes)]
        a.metadata["ort_profile_active_during_latency"] = False
        a.metadata["ort"]["providers"] = measured.get_providers()
        for batch in batches:
            wrapper.request_batch(batch)
        wrapper.metadata.update(a.metadata)
    except BaseException:
        a.model.encoder.forward = original
        a.ort_session = None
        a.ort_profile_checked = False
        a.batch_ort_ready = False
        wrapper._backend_installed = False
        if hasattr(a, "restore_encoder"):
            del a.restore_encoder
        if session is not None:
            try:
                session.end_profiling()
            except Exception:
                pass  # Cleanup must not replace an OOM or provider-validation failure.
        raise
    finally:
        onnx_service.VALIDATION_TEXTS = old_texts

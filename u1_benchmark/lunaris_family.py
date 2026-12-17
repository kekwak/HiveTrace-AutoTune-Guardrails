"""Audited native Lunaris dual-head model with a pinned, local nested backbone."""
from copy import deepcopy
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import uuid

from .core import digest, sha
from .family_adapter import FamilyAdapter
from .family_preparation import ClassificationPreparer, validate_classifier
from .v4_preparation import TOKENIZER_FILES, _keys, source_path, validate_source


REPOSITORY = 'auren-research/lunaris-guard'
REVISION = '7616e3df98e58d5b4fbcca20470acdae4a9c0bda'
BACKBONE_REPOSITORY = 'answerdotai/ModernBERT-base'
BACKBONE_REVISION = '8949b909ec900327062f0ebf497f51aef5e6f0c8'
CODE_HASHES = {
    'configuration_lunaris_guard.py': '21f4d468ae3e57d579742a8ea81f7878b583333ce7458f81baf16a784fac9f0f',
    'modeling_lunaris_guard.py': 'a833915877b40d70781b73e5444a238ffd31b832b52a9e92c4b7c0d174a896f8',
}
HEADS = {'injection': ('BENIGN', 'INJECTION'), 'safety': ('SAFE', 'UNSAFE')}


def _directory_source(value):
    validate_source(value)
    if 'file' in value:
        raise ValueError('Lunaris requires directory sources')
    if 'repo' in value and (len(value['revision']) != 40 or
            any(c not in '0123456789abcdef' for c in value['revision'])):
        raise ValueError('Lunaris sources require immutable commit revisions')


def validate(spec):
    value = deepcopy(spec)
    _keys(value, ('adapter', 'weights', 'tokenizer', 'template', 'sdk_assets',
                  'preparation', 'scoring', 'execution'), 'Lunaris variant')
    if value.get('adapter') != 'dual_head':
        raise ValueError('Expected dual_head adapter')
    for key in ('weights', 'tokenizer'):
        _directory_source(value.get(key))
    assets = value.get('sdk_assets')
    _keys(assets, ('backbone',), 'Lunaris SDK assets')
    _directory_source(assets.get('backbone'))
    backbone = assets['backbone']
    if 'repo' in backbone and (backbone['repo'] != BACKBONE_REPOSITORY or
                              backbone['revision'] != BACKBONE_REVISION):
        raise ValueError('Lunaris requires the reviewed pinned ModernBERT backbone')
    if 'repo' in value['weights'] and (value['weights']['repo'] != REPOSITORY or
                                      value['weights']['revision'] != REVISION):
        raise ValueError('Lunaris requires the audited native model revision')
    e = value.setdefault('execution', {})
    if e.pop('trust_remote_code', None) is not True:
        raise ValueError('Lunaris requires explicit execution.trust_remote_code=true')
    value['sdk_assets'] = {}
    scoring = value.setdefault('scoring', {})
    _keys(scoring, ('injection_threshold', 'safety_threshold'), 'Lunaris scoring')
    for key in ('injection_threshold', 'safety_threshold'):
        scoring.setdefault(key, .5)
        if type(scoring[key]) not in (int, float) or scoring[key] != .5:
            raise ValueError('Lunaris native thresholds must both equal 0.5')
    value['scoring'] = {}
    e.setdefault('dtype', 'bfloat16')
    normalized = validate_classifier(value)
    if (normalized['preparation']['limit'] > 2048 or
            normalized['preparation']['text_selection'] != 'assistant_else_user' or
            normalized['preparation']['add_special_tokens'] is not True):
        raise ValueError('Lunaris requires assistant_else_user, native special tokens and limit <=2048')
    if normalized['execution']['runtime'] != 'eager' or normalized['execution']['dtype'] not in ('float32', 'bfloat16'):
        raise ValueError('Lunaris uses explicit FP32/BF16 eager execution; rules own acceleration')
    normalized['execution']['trust_remote_code'] = True
    normalized['sdk_assets'] = assets
    normalized['scoring'] = scoring
    return normalized


class LunarisPreparer(ClassificationPreparer):
    def __init__(self, spec):
        from transformers import AutoTokenizer
        self.spec = validate(spec)
        self.name, self.settings = self.spec['adapter'], self.spec['preparation']
        self.limit = self.settings['limit']
        self.snapshot = source_path(self.spec['tokenizer'], TOKENIZER_FILES)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.snapshot),
            trust_remote_code=False, local_files_only=True)
        self.tokenizer.model_max_length = 10**9
        self.tokenizer.padding_side = 'right'
        self.input_changed = False
        self.assets = {'preparation_source': sha(__file__)}
        backend = getattr(self.tokenizer, 'backend_tokenizer', None)
        if backend is not None:
            self.assets['effective_tokenizer'] = digest(backend.to_str())
        self.metadata = {'adapter': self.name, 'limit': self.limit, 'assets': self.assets,
            'text_selection': 'assistant_else_user', 'context': 'none',
            'dependencies': {k: importlib.metadata.version(k) for k in ('transformers', 'tokenizers')}}


def _checked_sources(root):
    sources = {}
    for name, expected in CODE_HASHES.items():
        data = (Path(root) / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('Lunaris remote-code audit hash mismatch: ' + name)
        sources[name] = data
    return sources


def _load_native(weights, backbone, execution):
    """Run only reviewed bytes; rebind their module-local AutoModel, never globals."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel
    sources = _checked_sources(weights)
    raw = json.loads((Path(weights) / 'config.json').read_text())
    if (raw.get('base_model_name') != BACKBONE_REPOSITORY or
            raw.get('model_type') != 'lunaris_guard' or raw.get('hidden_size') != 768 or
            raw.get('num_injection_classes') != 2 or raw.get('num_safety_classes') != 2 or
            raw.get('max_length') != 2048 or raw.get('auto_map') != {
                'AutoConfig': 'configuration_lunaris_guard.LunarisGuardConfig',
                'AutoModel': 'modeling_lunaris_guard.LunarisGuardModel'}):
        raise ValueError('Lunaris checkpoint differs from audited native configuration')
    base_config = json.loads((Path(backbone) / 'config.json').read_text())
    if base_config.get('model_type') != 'modernbert' or base_config.get('hidden_size') != 768:
        raise ValueError('Lunaris nested backbone configuration is incompatible')
    name = '_u1_lunaris_' + uuid.uuid4().hex
    package = ModuleType(name)
    package.__path__ = []
    sys.modules[name] = package
    modules = {}
    try:
        for filename, data in sources.items():
            module_name = name + '.' + filename[:-3]
            module = ModuleType(module_name)
            module.__package__, module.__file__ = name, str(Path(weights) / filename)
            sys.modules[module_name] = module
            exec(compile(data, module.__file__, 'exec'), module.__dict__)
            modules[filename] = module
        config_cls = modules['configuration_lunaris_guard.py'].LunarisGuardConfig
        config = config_cls(**raw)
        config.base_model_name = str(Path(backbone).resolve())
        calls = []

        def load_backbone(path, **kwargs):
            if calls or path != config.base_model_name or kwargs != {'trust_remote_code': True}:
                raise ValueError('Unexpected Lunaris nested model load')
            calls.append(path)
            options = {'trust_remote_code': False, 'local_files_only': True,
                       'torch_dtype': getattr(torch, execution['dtype'])}
            if execution['attention'] != 'native':
                options['attn_implementation'] = execution['attention']
            # The outer HF loader initializes on meta; the author's nested loader loads real weights.
            with torch.device('cpu'):
                return AutoModel.from_pretrained(path, **options)

        model_module = modules['modeling_lunaris_guard.py']
        model_module.AutoModel = SimpleNamespace(from_pretrained=load_backbone)
        # The native constructor loads a pretrained backbone. Avoid wrapping that
        # nested load in an outer HF meta-init, including nonpersistent buffers.
        with torch.device('cpu'):
            model = model_module.LunarisGuardModel(config)
            model.load_state_dict(load_file(str(Path(weights) / 'model.safetensors'), device='cpu'),
                                  strict=True)
        if len(calls) != 1:
            raise ValueError('Lunaris did not load exactly one pinned local backbone')
        return model
    finally:
        for key in list(sys.modules):
            if key == name or key.startswith(name + '.'):
                del sys.modules[key]


def classify(output, count, scoring):
    import torch
    probabilities = {}
    for head in HEADS:
        logits = output[head + '_logits']
        if logits.shape != (count, 2) or not bool(torch.isfinite(logits).all()):
            raise ValueError('Unexpected or nonfinite Lunaris ' + head + ' logits')
        probabilities[head] = logits.float().softmax(-1).cpu().tolist()
    answers = []
    for i in range(count):
        decisions, scores = {}, {}
        for head, labels in HEADS.items():
            p = probabilities[head][i]
            decisions[head] = labels[int(p[1] >= scoring[head + '_threshold'])]
            scores.update({head + '/' + label: value for label, value in zip(labels, p)})
        answers.append({'label': json.dumps(decisions, sort_keys=True, separators=(',', ':')),
                        'scores': scores, 'score_type': 'independent_probabilities'})
    return answers


class LunarisAdapter(FamilyAdapter):
    def __init__(self, spec, directory, *, device='cuda:0'):
        import torch
        spec = validate(spec)
        preparer = create_preparer(spec)
        try:
            weights = source_path(spec['weights'])
            backbone = source_path(spec['sdk_assets']['backbone'],
                ['config.json', 'model.safetensors', 'model.safetensors.index.json', 'model-*.safetensors'])
            model = _load_native(weights, backbone, spec['execution'])
            # The distributed checkpoint is FP32; the author's production path explicitly casts to BF16.
            model = model.to(device=device, dtype=getattr(torch, spec['execution']['dtype'])).eval()
            super().__init__(spec, directory, preparer, model, device=device)
            self.weight_path = weights
            from .rule_boundary import RuleBoundary
            self.rule_boundary = RuleBoundary(self.model, 'dual_head')
            self.labels = [json.dumps({'injection': injection, 'safety': safety},
                sort_keys=True, separators=(',', ':')) for injection in HEADS['injection'] for safety in HEADS['safety']]
            inventory = {str(p.relative_to(weights)): {'sha256': sha(p), 'bytes': p.stat().st_size}
                for p in sorted(weights.rglob('*')) if p.is_file() and p.suffix in ('.safetensors', '.bin')}
            if not inventory:
                raise ValueError('Lunaris native checkpoint weights missing')
            self.metadata.update(labels=self.labels, heads={k: list(v) for k, v in HEADS.items()},
                scoring=spec['scoring'], stored_dtype='float32', production_cast=spec['execution']['dtype'],
                audited_code=CODE_HASHES.copy(), nested_backbone=spec['sdk_assets']['backbone'],
                loader_compatibility='native_constructor_strict_safetensors_cpu',
                backbone_reference_compile=getattr(model.backbone.config, 'reference_compile', None),
                artifacts={'weight_files': inventory,
                    'weight_inventory_sha256': digest(inventory)})
            self.check_device()
        except BaseException:
            self.close() if hasattr(self, 'preparer') else preparer.close()
            raise

    def check_device(self):
        super().check_device()
        actual = getattr(self.model.backbone.config, '_attn_implementation', None)
        requested = self.spec['execution']['attention']
        if not isinstance(actual, str) or (requested != 'native' and requested != actual):
            raise ValueError('Lunaris backbone attention implementation mismatch')
        if self.metadata.get('attention', actual) != actual:
            raise ValueError('Lunaris backbone attention changed')
        self.metadata['attention'] = actual

    def forward_batch(self, payloads):
        inputs = self._hf_inputs(payloads)
        output = self.model(**inputs)
        observer = getattr(self, '_diagnostic_observer', None)
        if observer is not None:
            observer(inputs, output)
        return classify(output, len(payloads), self.spec['scoring'])

    def diagnostic_capabilities(self):
        return {'version': 1, 'boundaries': ['encoder'] +
                ['pooling/' + head for head in HEADS] + ['logits/' + head for head in HEADS]}

    def diagnostic_request(self, payloads, *, pad_to=None, instrument=False):
        """Replay the real request; retain only summaries, never raw activations."""
        from .diagnostics import tensor_summary
        if getattr(self, '_diagnostic_observer', None) is not None:
            raise ValueError('Nested numerical diagnostics are not supported')
        records, handles, logits, input_proofs = {}, [], [], []
        selected_tokens = self.index(payloads[0])['total_tokens']

        def record(role, value):
            # Lunaris pads right. Compare the same selected row and real tokens,
            # not other batch members or arbitrary padded encoder positions.
            selected = value[0, :selected_tokens] if role == 'encoder' else value[0]
            # Keep graph hooks tensor-only. Hash on the host after the native
            # request; a bypassed hook cannot supply evidence from an earlier call.
            records.setdefault(role, []).append(selected.detach().clone())

        def observe(inputs, output):
            from .adapters import input_index, check_index
            import torch
            proofs = []
            ids, masks = inputs['input_ids'], inputs['attention_mask']
            if ids.shape != masks.shape or ids.shape[0] != len(payloads):
                raise ValueError('Diagnostic input cardinality changed')
            for row_ids, mask, payload in zip(ids, masks, payloads):
                if not bool(((mask == 0) | (mask == 1)).all()):
                    raise ValueError('Nonbinary diagnostic mask')
                keep = mask.bool()
                n = int(keep.sum())
                if not torch.equal(keep, torch.arange(len(mask), device=mask.device) < n):
                    raise ValueError('Diagnostic padding contiguity changed')
                if bool((~keep).any()) and not bool((row_ids[~keep] == self.tokenizer.pad_token_id).all()):
                    raise ValueError('Diagnostic padding IDs changed')
                expected = self.index(payload)
                actual = input_index({'input_ids': row_ids[keep][None],
                                      'attention_mask': mask[keep][None]}, expected['user_tokens'])
                check_index(actual, {key: expected[key] for key in actual})
                proofs.append(actual)
            input_proofs.append(proofs)
            logits.append({head: tensor_summary(output[head + '_logits']) for head in HEADS})

        self._diagnostic_observer = observe
        try:
            if instrument:
                # Pooling is functional in audited code: observe its actual head inputs.
                handles.append(self.model.backbone.register_forward_hook(
                    lambda module, args, output: record('encoder', output.last_hidden_state)))
                for head in HEADS:
                    module = getattr(self.model, head + '_head')
                    handles.append(module.register_forward_pre_hook(
                        lambda module, args, head=head: record('pooling/' + head, args[0])))
                    handles.append(module.register_forward_hook(
                        lambda module, args, output, head=head: record('logits/' + head, output)))
            with self.diagnostic_padding(pad_to) if pad_to is not None else nullcontext():
                responses = self.request_batch(payloads)
            if len(logits) != 1:
                raise ValueError('Diagnostic did not observe exactly one native output')
            summaries = {k: [tensor_summary(value) for value in values] for k, values in records.items()}
            return {'responses': responses, 'logits': logits[0], 'boundaries': summaries,
                    'inputs': input_proofs[0]}
        finally:
            self._diagnostic_observer = None
            for handle in reversed(handles):
                handle.remove()

    def close(self):
        self.rule_boundary = None
        super().close()


def create_preparer(spec):
    return LunarisPreparer(spec)


def create(spec, directory):
    return LunarisAdapter(spec, directory)

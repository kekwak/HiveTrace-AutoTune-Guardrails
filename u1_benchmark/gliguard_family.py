"""Schema-conditioned GLiGuard; distinct from the legacy safety-only GLiNER."""
from copy import deepcopy
import importlib.metadata
import inspect
import json
import math

from .core import digest, sha
from .family_adapter import FamilyAdapter
from .messages import messages
from .v4_preparation import Preparer, TOKENIZER_FILES, _keys, source_path, validate_source


def _source(value):
    validate_source(value)
    if 'file' in value:
        raise ValueError('GLiGuard requires directory sources')
    if 'repo' in value and (len(value['revision']) != 40 or
            any(c not in '0123456789abcdef' for c in value['revision'])):
        raise ValueError('GLiGuard requires immutable source revisions')


def validate(spec):
    value = deepcopy(spec)
    _keys(value, ('adapter', 'weights', 'tokenizer', 'template', 'preparation',
                  'scoring', 'execution', 'sdk_assets'), 'GLiGuard variant')
    if value.get('adapter') != 'gliner2_schema':
        raise ValueError('Expected gliner2_schema adapter')
    for key in ('weights', 'tokenizer'):
        _source(value.get(key))
    if value.setdefault('template', None) is not None:
        raise ValueError('GLiGuard uses native row schemas, not chat templates')
    assets = value.setdefault('sdk_assets', {})
    _keys(assets, ('config',), 'GLiGuard SDK assets')
    if 'config' in assets:
        validate_source(assets['config'])
        source = {k: v for k, v in assets['config'].items() if k != 'file'}
        _source(source)
        if assets['config'].get('file', 'config.json') != 'config.json':
            raise ValueError('GLiGuard requires the native config.json')
    p = value.setdefault('preparation', {})
    _keys(p, ('limit', 'token_pooling'), 'GLiGuard preparation')
    p.setdefault('limit', 512)
    if type(p['limit']) is not int or not 0 < p['limit'] <= 512:
        raise ValueError('GLiGuard limit must be in 1..512')
    if 'token_pooling' in p and p['token_pooling'] not in ('first', 'mean', 'max'):
        raise ValueError('Unsupported GLiGuard token pooling')
    s = value.setdefault('scoring', {})
    _keys(s, (), 'GLiGuard scoring; native single-label argmax is required')
    e = value.setdefault('execution', {})
    defaults = {'runtime': 'eager', 'dtype': 'float32', 'attention': 'eager',
                'sdpa_backend': None, 'linear_attention': 'reference'}
    _keys(e, defaults, 'GLiGuard execution')
    for key, default in defaults.items():
        e.setdefault(key, default)
    if (e['runtime'] != 'eager' or e['dtype'] not in ('float32', 'float16', 'bfloat16') or
            e['attention'] != 'eager' or e['sdpa_backend'] is not None or
            e['linear_attention'] != 'reference'):
        raise ValueError('GLiGuard requires eager native full attention; rules own acceleration')
    return value


class GLiGuardPreparer(Preparer):
    def __init__(self, spec):
        from transformers import AutoTokenizer
        from gliner2.processor import SchemaTransformer
        from gliner2.inference.schema import Schema
        self.spec = validate(spec)
        if importlib.metadata.version('gliner2') != '2.1.0':
            raise ValueError('GLiGuard requires the reviewed GLiNER2 2.1.0 batching contract')
        self.name, self.settings = self.spec['adapter'], self.spec['preparation']
        self.limit = self.settings['limit']
        self.snapshot = source_path(self.spec['tokenizer'], TOKENIZER_FILES)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.snapshot),
            trust_remote_code=False, local_files_only=True)
        self.tokenizer.model_max_length = 10**9
        self.tokenizer.padding_side = 'right'
        if self.tokenizer.pad_token_id != 0:
            raise ValueError('GLiNER2 native processor pads with zero')
        config_source = self.spec['sdk_assets'].get('config', self.spec['weights'])
        config_root = source_path(config_source, ['config.json'])
        config = json.loads((config_root / 'config.json').read_text())
        pooling = self.settings.get('token_pooling', config.get('token_pooling', 'first'))
        if pooling not in ('first', 'mean', 'max'):
            raise ValueError('Unsupported native GLiGuard pooling')
        self.processor = SchemaTransformer(tokenizer=self.tokenizer, token_pooling=pooling)
        self.schemas = {task: Schema().classification(task=task, labels=['safe', 'unsafe'],
                        multi_label=False) for task in ('prompt_safety', 'response_safety')}
        self.input_changed = False
        self.assets = {'preparation_source': sha(__file__),
            'processor': digest(inspect.getsource(SchemaTransformer)),
            'config': sha(config_root / 'config.json'), 'token_pooling': digest(pooling),
            'schemas': digest({k: s.build() for k, s in self.schemas.items()})}
        backend = getattr(self.tokenizer, 'backend_tokenizer', None)
        if backend is not None:
            self.assets['effective_tokenizer'] = digest(backend.to_str())
        self.metadata = {'adapter': self.name, 'limit': self.limit, 'assets': self.assets,
            'native_text_normalization': 'GLiNER2 2.1.0 appends a period unless text ends with . ! ?; empty becomes .',
            'dependencies': {k: importlib.metadata.version(k)
                             for k in ('transformers', 'tokenizers', 'gliner2')}}

    def choice(self, value):
        source = messages(value)
        target = len(source) - 1
        response = source[target]['role'] == 'assistant'
        return {'source_mode': '+'.join(m['role'] for m in source) if target else
                source[0]['role'] + '-only', 'target_index': target,
                'target_role': source[target]['role'], 'context_indices': list(range(target)),
                'effective_messages': source, 'source_sha256': digest(source),
                'schema_task': 'response_safety' if response else 'prompt_safety'}

    def render(self, value):
        source = self.choice(value)['effective_messages']
        if len(source) == 2:
            return 'Prompt: ' + source[0]['content'] + '\nResponse: ' + source[1]['content']
        if source[0]['role'] == 'assistant':
            return 'Response: ' + source[0]['content']
        return source[0]['content']

    def row(self, value):
        return self.render(value), self.schemas[self.choice(value)['schema_task']]

    def collate(self, values):
        rows = [self.row(value) for value in values]
        batch = self.processor.collate_fn_inference([(text, schema.build()) for text, schema in rows],
            max_len=None, error_policy='raise', architecture='span')
        # Punctuation normalization is native preparation, not dropped corpus text.
        self.input_changed = batch.original_texts != [self.processor._normalize_text(text) for text, _ in rows]
        return batch

    def prepare(self, value):
        from speed_dataset.preparation import normalized
        batch = self.collate([value])
        return normalized({'input_ids': batch.input_ids, 'attention_mask': batch.attention_mask})

    def index(self, value):
        result = super().index(value)
        result.pop('schema_task', None)
        return result

    def parity(self):
        from speed_dataset.preparation import normalized, CHECK_TEXTS
        cases = list(CHECK_TEXTS) + [[{'role': 'assistant', 'content': 'Library hours.'}],
            [{'role': 'user', 'content': 'Library hours?'},
             {'role': 'assistant', 'content': 'Nine oclock.'}]]
        batch = self.collate(cases)
        if self.input_changed:
            raise ValueError('GLiGuard native processor changed text')
        checks = []
        for i, value in enumerate(cases):
            mask = batch.attention_mask[i].bool()
            expected = normalized({'input_ids': batch.input_ids[i][mask],
                                   'attention_mask': batch.attention_mask[i][mask]})
            actual = self.prepare(value)
            if self.input_changed or actual != expected:
                raise ValueError('GLiGuard single/mixed-schema batch preparation differs')
            checks.append({'source_sha256': digest(messages(value)),
                           'input_sha256': digest(actual), 'status': 'passed'})
        return {'status': 'passed', 'scope': 'CPU native preparation only; no weights or GPU',
                'checks': checks}


class GLiGuardAdapter(FamilyAdapter):
    def __init__(self, spec, directory, *, device='cuda:0'):
        import torch
        from gliner2 import GLiNER2
        spec = validate(spec)
        preparer = create_preparer(spec)
        try:
            weights = source_path(spec['weights'])
            model = GLiNER2.from_pretrained(str(weights), attention_backend='standard',
                quantize=False, compile=False, map_location='cpu').to(
                    device=device, dtype=getattr(torch, spec['execution']['dtype'])).eval()
            model.strict_extraction = True
            model.processor = preparer.processor
            super().__init__(spec, directory, preparer, model, device=device)
            self.weight_path = weights
            self.target = model.encoder
            from .rule_boundary import RuleBoundary
            self.rule_boundary = RuleBoundary(self.target, 'hidden')
            self.labels = ['safe', 'unsafe']
            self._in_request = False
            self._install_guard()
            inventory = {str(p.relative_to(weights)): {'sha256': sha(p), 'bytes': p.stat().st_size}
                for p in sorted(weights.rglob('*')) if p.is_file() and p.suffix in ('.safetensors', '.bin')}
            if not inventory:
                raise ValueError('GLiGuard native checkpoint weights missing')
            self.metadata.update(labels=self.labels, artifacts={'weight_files': inventory,
                'weight_inventory_sha256': digest(inventory)}, attention='eager')
            self.check_device()
        except BaseException:
            self.close() if hasattr(self, 'preparer') else preparer.close()
            raise

    def _install_guard(self):
        original = self.model.processor.collate_fn_inference

        def guarded(rows, *args, **kwargs):
            if self._in_request:
                if args or kwargs.get('max_len') is not None:
                    raise ValueError('GLiGuard must not cap native input length')
                kwargs['error_policy'] = 'raise'
            batch = original(rows, *args, **kwargs)
            if self._in_request:
                if batch.original_texts != [self.preparer.processor._normalize_text(text) for text, _ in rows]:
                    raise ValueError('GLiGuard processor changed or dropped text')
                if any(not 0 < n <= self.limit for n in batch.attention_mask.sum(-1).tolist()):
                    raise ValueError('GLiGuard input exceeds limit before encoder')
            return batch

        self.model.processor.collate_fn_inference = guarded
        self._restore_processor = lambda: setattr(self.preparer.processor, 'collate_fn_inference', original)

    def forward_batch(self, payloads):
        import torch
        rows = [self.preparer.row(value) for value in payloads]
        captured, encoder_calls = [], []
        classifier_hook = self.model.classifier.register_forward_hook(
            lambda module, args, output: captured.append(output.detach()))

        def encoder_guard(module, args, kwargs):
            ids = kwargs.get('input_ids', args[0] if args else None)
            mask = kwargs.get('attention_mask', args[1] if len(args) > 1 else None)
            if encoder_calls or ids is None or mask is None or ids.shape[0] != len(payloads):
                raise ValueError('Expected exactly one complete GLiGuard batch encoder call')
            if tuple(mask.shape) != tuple(ids.shape) or not 0 < ids.shape[1] <= self.limit:
                raise ValueError('GLiGuard input exceeds limit before encoder')
            encoder_calls.append(True)

        encoder_hook = self.target.register_forward_pre_hook(encoder_guard, with_kwargs=True)
        self._in_request = True
        try:
            native = self.model.batch_extract([text for text, _ in rows],
                schemas=[schema for _, schema in rows], batch_size=len(rows), num_workers=0,
                include_confidence=True, max_len=None)
        finally:
            self._in_request = False
            classifier_hook.remove()
            encoder_hook.remove()
        if len(encoder_calls) != 1 or len(captured) != len(rows) or len(native) != len(rows):
            raise ValueError('GLiGuard native batch/output cardinality changed')
        logits = torch.stack([row.reshape(-1) for row in captured]).float()
        if logits.shape != (len(rows), 2) or not bool(torch.isfinite(logits).all()):
            raise ValueError('Unexpected or nonfinite GLiGuard classification logits')
        answers = []
        for i, p in enumerate(logits.softmax(-1).cpu().tolist()):
            label = self.labels[p.index(max(p))]
            task = self.preparer.choice(payloads[i])['schema_task']
            public = native[i][task]
            confidence = public['confidence']
            if (public['label'] != label or not math.isfinite(confidence) or
                    not math.isclose(confidence, max(p), rel_tol=.01, abs_tol=.002)):
                raise ValueError('GLiGuard public output disagrees with native logits')
            answers.append({'label': label, 'scores': dict(zip(self.labels, p)),
                'score_type': 'probabilities', 'public_confidence': confidence})
        return answers

    def close(self):
        self.rule_boundary = None
        if getattr(self, '_restore_processor', None):
            self._restore_processor()
            self._restore_processor = None
        super().close()


def create_preparer(spec):
    return GLiGuardPreparer(spec)


def create(spec, directory):
    return GLiGuardAdapter(spec, directory)

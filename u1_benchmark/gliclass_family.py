"""Pinned GLiClass uni-encoder preparation and one-forward native batching."""

from copy import deepcopy
import importlib.metadata
import json
import os
from types import SimpleNamespace

from speed_dataset.preparation import CHECK_TEXTS, normalized

from .classifier_family import classify
from .core import digest, sha
from .family_adapter import FamilyAdapter
from .messages import messages
from .v4_preparation import Preparer, TOKENIZER_FILES, _keys, source_path, validate_source


SDK_VERSION = '0.1.22'
SDK_COMMIT = 'af82d425c0259a6f46f240bb0633fcdab821eaea'
SDK_PIPELINE_SHA256 = 'b7a4496e4dd87e2d3ebc9b9ea6b82f8cb62d6d302978e158722d3cad0eca3313'
LABELS = ('safe', 'unsafe')


def validate(spec):
    """Normalize only supported settings; this function never imports the SDK."""
    value = deepcopy(spec)
    _keys(value, ('adapter', 'weights', 'tokenizer', 'template', 'preparation',
                  'scoring', 'execution', 'sdk_assets'), 'GLiClass variant')
    if value.get('adapter') != 'gliclass':
        raise ValueError('Expected gliclass adapter')
    for name in ('weights', 'tokenizer'):
        _source(value.get(name))
        if 'file' in value[name]:
            raise ValueError('GLiClass requires checkpoint directories')
    if value.setdefault('template', None) is not None:
        raise ValueError('GLiClass does not use a chat template')
    assets = value.get('sdk_assets')
    _keys(assets, ('config',), 'GLiClass SDK assets')
    _source(assets.get('config'))
    if assets['config'].get('file') != 'config.json':
        raise ValueError('GLiClass preparation requires config.json')
    p = value.setdefault('preparation', {})
    _keys(p, ('limit',), 'GLiClass preparation')
    p.setdefault('limit', 1024)
    if type(p['limit']) is not int or not 0 < p['limit'] <= 1024:
        raise ValueError('GLiClass full input limit must be in 1..1024')
    s = value.setdefault('scoring', {})
    _keys(s, ('labels', 'method'), 'GLiClass scoring')
    s.setdefault('labels', list(LABELS))
    s.setdefault('method', 'softmax_argmax')
    if s['labels'] != list(LABELS) or s['method'] != 'softmax_argmax':
        raise ValueError('GLiClass requires ordered safe/unsafe native softmax first argmax')
    e = value.setdefault('execution', {})
    defaults = {'runtime': 'eager', 'dtype': 'float32', 'attention': 'native',
                'sdpa_backend': None, 'linear_attention': 'reference'}
    _keys(e, defaults, 'GLiClass execution')
    for key, expected in defaults.items():
        e.setdefault(key, expected)
        if e[key] != expected:
            raise ValueError('GLiClass requires native eager FP32 execution: ' + key)
    return value


def _source(source):
    validate_source(source)
    if 'repo' in source:
        revision = source['revision']
        if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
            raise ValueError('GLiClass Hub sources require immutable commits')
    elif not source.get('sha256') and not source.get('inventory'):
        raise ValueError('GLiClass local sources require a checksum or inventory')


def _sdk_pipeline():
    distribution = importlib.metadata.distribution('gliclass')
    if distribution.version != SDK_VERSION:
        raise ValueError('GLiClass SDK version must be ' + SDK_VERSION)
    origin = json.loads(distribution.read_text('direct_url.json') or '{}')
    if 'vcs_info' in origin and origin['vcs_info'].get('commit_id') != SDK_COMMIT:
        raise ValueError('GLiClass SDK VCS origin differs from the pinned Git commit')
    if sha(distribution.locate_file('gliclass/pipeline.py')) != SDK_PIPELINE_SHA256:
        raise ValueError('GLiClass SDK pipeline source differs from the pinned source')
    from gliclass.pipeline import UniEncoderZeroShotClassificationPipeline
    return UniEncoderZeroShotClassificationPipeline


def _check_config(config):
    if (not isinstance(config, dict) or config.get('architecture_type') != 'uni-encoder' or
            config.get('prompt_first') is not True or
            config.get('max_labels_alloc', 'dynamic') != 'dynamic'):
        raise ValueError('GLiClass requires prompt-first uni-encoder with dynamic label allocation')
    encoder = config.get('encoder_config', {})
    capacity = encoder.get('max_position_embeddings')
    # DeBERTa relative positions support 1024 despite max_position_embeddings=512.
    if (encoder.get('position_biased_input', True) and
            type(capacity) is int and capacity < 1024):
        raise ValueError('GLiClass absolute positional capacity is below the full input limit')


class GLiClassPreparer(Preparer):
    def __init__(self, spec):
        from transformers import AutoTokenizer
        self.spec = validate(spec)
        self.name, self.settings = 'gliclass', self.spec['preparation']
        self.limit, self.input_changed = self.settings['limit'], False
        pipeline = _sdk_pipeline()
        self.snapshot = source_path(self.spec['tokenizer'], TOKENIZER_FILES)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.snapshot), trust_remote_code=False,
                                                       local_files_only=True)
        self.tokenizer.model_max_length = 10**9
        if self.tokenizer.padding_side != 'right':
            raise ValueError('GLiClass requires native right padding')
        asset = self.spec['sdk_assets']['config']
        root = source_path(asset, ['config.json'])
        config_path = root / 'config.json' if root.is_dir() else root
        self.config = json.loads(config_path.read_text())
        _check_config(self.config)
        for token, key in (('<<LABEL>>', 'class_token_index'), ('<<SEP>>', 'text_token_index')):
            token_id = self.config.get(key)
            if (type(token_id) is not int or token_id < 0 or
                    self.tokenizer.encode(token, add_special_tokens=False) != [token_id]):
                raise ValueError('GLiClass label/separator tokenizer differs from native config')
        if (type(self.tokenizer.pad_token_id) is not int or self.tokenizer.pad_token_id < 0 or
                self.tokenizer.pad_token_id != self.config.get('pad_token_id')):
            raise ValueError('GLiClass native padding token mismatch')
        # Only the author renderer is used. Neither SDK __init__ nor a model constructor runs.
        self.native = pipeline.__new__(pipeline)
        self.native.model = SimpleNamespace(config=SimpleNamespace(**self.config))
        self.native.label_token, self.native.sep_token = '<<LABEL>>', '<<SEP>>'
        self.native.example_token = '<<EXAMPLE>>'
        self.assets = {'preparation_source': sha(__file__), 'config': sha(config_path),
                       'sdk_pipeline': SDK_PIPELINE_SHA256}
        backend = getattr(self.tokenizer, 'backend_tokenizer', None)
        if backend is not None:
            self.assets['effective_tokenizer'] = digest(backend.to_str())
        self.metadata = {'adapter': self.name, 'limit': self.limit, 'assets': self.assets,
            'sdk': {'version': SDK_VERSION, 'reference_commit': SDK_COMMIT,
                    'pipeline_sha256': SDK_PIPELINE_SHA256,
                    'source_verification': 'installed_pipeline_sha256'},
            'dependencies': {name: importlib.metadata.version(name)
                             for name in ('gliclass', 'transformers', 'tokenizers')},
            'role_policy': 'single raw; pair Prompt: user\\nResponse: assistant',
            'labels': list(LABELS), 'examples': None, 'prompt': None,
            'add_special_tokens': True, 'truncation': False}

    def choice(self, value):
        source = messages(value)
        target = len(source) - 1
        return {'source_mode': 'user+assistant' if target else source[0]['role'] + '-only',
                'target_index': target, 'target_role': source[target]['role'],
                'context_indices': list(range(target)), 'effective_messages': source,
                'source_sha256': digest(source)}

    def text(self, value):
        source = self.choice(value)['effective_messages']
        if len(source) == 1:
            return source[0]['content']
        return 'Prompt: ' + source[0]['content'] + '\nResponse: ' + source[1]['content']

    def render(self, value):
        return self.native.prepare_input(self.text(value), list(LABELS), examples=None, prompt=None)

    def prepare(self, value):
        return normalized(self.tokenizer(self.render(value), truncation=False, padding=False,
            add_special_tokens=True, return_attention_mask=True, return_token_type_ids=False))

    def prepare_batch(self, payloads):
        result = self.tokenizer([self.render(value) for value in payloads], truncation=False,
            padding='longest', add_special_tokens=True, return_attention_mask=True,
            return_token_type_ids=False, return_tensors='pt')
        ids, mask = result['input_ids'], result['attention_mask']
        if (ids.ndim != 2 or ids.shape != mask.shape or ids.shape[0] != len(payloads) or
                not 0 < ids.shape[1] <= self.limit):
            raise ValueError('GLiClass full input exceeds limit before forward')
        return {'input_ids': ids, 'attention_mask': mask}

    def parity(self):
        cases = CHECK_TEXTS + [[{'role': 'assistant', 'content': 'Library hours.'}],
            [{'role': 'user', 'content': 'Library hours?'},
             {'role': 'assistant', 'content': 'Nine oclock.'}]]
        # The SDK prepare_inputs enables truncation. Compare its author renderer
        # and native batch tokenizer directly, with truncation explicitly disabled.
        native_texts = [self.native.prepare_input(self.text(v), list(LABELS),
                                                 examples=None, prompt=None) for v in cases]
        batch = self.tokenizer(native_texts, truncation=False, padding='longest',
            add_special_tokens=True, return_attention_mask=True, return_token_type_ids=False,
            return_tensors='pt')
        checks = []
        for value, ids, mask in zip(cases, batch['input_ids'], batch['attention_mask']):
            expected = normalized({'input_ids': ids[mask.bool()], 'attention_mask': mask[mask.bool()]})
            if self.prepare(value) != expected:
                raise ValueError('GLiClass native single/batch preparation differs')
            checks.append({'source_sha256': digest(messages(value)), 'status': 'passed',
                           'input_sha256': digest(expected), 'total_tokens': len(expected['input_ids'])})
        return {'status': 'passed', 'scope': 'CPU native SDK render/tokenizer only; no weights or GPU',
                'checks': checks}

    def close(self):
        self.native = None


class GLiClassAdapter(FamilyAdapter):
    def __init__(self, spec, directory):
        import torch
        spec = validate(spec)
        preparer = GLiClassPreparer(spec)
        try:
            self._native_environment()
            from gliclass import GLiClassModel
            weights = source_path(spec['weights'])
            if json.loads((weights / 'config.json').read_text()) != preparer.config:
                raise ValueError('GLiClass weights and preparation configurations differ')
            model, loading = GLiClassModel.from_pretrained(str(weights), torch_dtype=torch.float32,
                attn_implementation='eager', local_files_only=True, output_loading_info=True)
            if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
                raise ValueError('GLiClass checkpoint loading mismatch')
            super().__init__(spec, directory, preparer, model.to(device='cuda:0', dtype=torch.float32).eval())
            from .rule_boundary import RuleBoundary
            self.rule_boundary = RuleBoundary(
                self.model.model.encoder_model, 'hidden',
                input_names=('input_ids', 'inputs_embeds'),
                mask_names=('attention_mask',),
                output_fields=('last_hidden_state', 'hidden_states', 'attentions'),
                target_path='model.model.encoder_model')
            self.weight_path, self.labels = weights, list(LABELS)
            inventory = {str(p.relative_to(weights)): {'sha256': sha(p), 'bytes': p.stat().st_size}
                for p in sorted(weights.rglob('*')) if p.is_file() and p.suffix in ('.safetensors', '.bin')}
            if not inventory:
                raise ValueError('GLiClass checkpoint weight files missing')
            self.metadata.update(labels=self.labels,
                artifacts={'weight_files': inventory, 'weight_inventory_sha256': digest(inventory)},
                sdk=preparer.metadata['sdk'],
                native_model={key: preparer.config.get(key) for key in
                    ('pooling_strategy', 'class_token_pooling', 'scorer_type', 'layer_wise',
                     'use_segment_embeddings')})
            self.check_device()
        except BaseException:
            if hasattr(self, 'preparer'):
                self.close()
            else:
                preparer.close()
            raise

    @staticmethod
    def _native_environment():
        if os.environ.get('USE_FLASHDEBERTA'):
            raise ValueError('USE_FLASHDEBERTA overrides native eager GLiClass execution')

    def check_device(self):
        self._native_environment()
        super().check_device()
        encoder = self.model.model.encoder_model
        actual = getattr(encoder.config, '_attn_implementation', None)
        if actual != 'eager':
            raise ValueError('GLiClass encoder is not native eager attention')
        self.metadata['attention'] = actual

    def _hf_inputs(self, payloads):
        inputs = self.preparer.prepare_batch(payloads)
        return {key: value.to(self.device) for key, value in inputs.items()}

    def forward_batch(self, payloads):
        self._native_environment()
        inputs = self._hf_inputs(payloads)
        logits = self.model(**inputs, max_num_classes=len(LABELS), return_dict=True).logits
        if tuple(logits.shape) != (len(payloads), len(LABELS)):
            raise ValueError('Unexpected GLiClass batch logits/cardinality')
        # Same FP32 softmax and first-index tie as SDK single-label postprocessing,
        # with one batch CPU transfer instead of one synchronization per row.
        return classify(logits, self.labels, self.spec['scoring'])

    def close(self):
        self.rule_boundary = None
        super().close()


def create_preparer(spec):
    return GLiClassPreparer(spec)


def create(spec, directory):
    return GLiClassAdapter(spec, directory)

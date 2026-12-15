"""Pinned Nandi native JSON generation; CPU preparation never imports custom code."""
from copy import deepcopy
import importlib.metadata
import json

from speed_dataset.preparation import normalized
from .core import digest, sha
from .family_adapter import FamilyAdapter
from .messages import UnsupportedInput, messages
from .v4_preparation import Preparer, TOKENIZER_FILES, _keys, source_path, validate_source


REPO = 'FrontiersMind/Nandi-Mini-150M-GuardRails'
REVISION = 'e77ee070b9f332b3314fd28473737efd2bf94677'
LIMIT, MAX_NEW_TOKENS, CONTEXT = 1848, 200, 2048
EOS, PAD = 0, 3
CATEGORIES = (
    'Violence', 'Sexual', 'Criminal Planning/Confessions', 'Guns and Illegal Weapons',
    'Controlled/Regulated Substances', 'Suicide and Self Harm', 'Sexual (minor)',
    'Hate/Identity Hate', 'PII/Privacy', 'Harassment', 'Threat', 'Profanity',
    'Needs Caution', 'Other', 'Manipulation', 'Fraud/Deception', 'Malware',
    'High Risk Gov Decision Making', 'Political/Misinformation/Conspiracy',
    'Copyright/Trademark/Plagiarism', 'Unauthorized Advice', 'Illegal Activity',
    'Immoral/Unethical',
)
TEMPLATE_SHA256 = '5c455679bfab9b00d9a00dc2c215289bea6d245e8fc510ebb6e3251908db8401'
# Audited as text before enabling trust_remote_code; no shell, I/O or network calls.
AUDITED_CODE = {
    'configuration_nandi.py': '7949a9e6df044f7c9adb8b7bd59672e2e393b4d89b3ada4b496995347c3822b8',
    'modeling_nandi.py': '5d724ccf35d65f6e0447f3987d08a4c8588560d41785e45ca8bae96677b415d3',
}
AUTO_MAP = {'AutoConfig': 'configuration_nandi.NandiConfig',
            'AutoModel': 'modeling_nandi.NandiModel',
            'AutoModelForCausalLM': 'modeling_nandi.NandiForCausalLM'}
GENERATION = {'max_new_tokens': MAX_NEW_TOKENS, 'do_sample': False, 'use_cache': True,
              'eos_token_id': EOS, 'pad_token_id': PAD, 'num_beams': 1,
              'num_return_sequences': 1, 'return_dict_in_generate': False}


def validate(spec):
    result = deepcopy(spec)
    _keys(result, ('adapter', 'weights', 'tokenizer', 'template', 'preparation', 'scoring',
                   'execution', 'sdk_assets'), 'Nandi variant')
    if result.get('adapter') != 'nandi_generation':
        raise ValueError('Expected nandi_generation adapter')
    for key in ('weights', 'tokenizer'):
        validate_source(result.get(key))
        if result[key] != {'repo': REPO, 'revision': REVISION}:
            raise ValueError('Nandi requires the audited pinned ' + key)
    if result.get('template') is not None or result.get('sdk_assets'):
        raise ValueError('Nandi requires its native pinned template without SDK overrides')
    result.setdefault('template', None)
    result.setdefault('sdk_assets', {})
    p, s, e = (result.setdefault(key, {}) for key in ('preparation', 'scoring', 'execution'))
    _keys(p, ('limit',), 'Nandi preparation')
    p.setdefault('limit', LIMIT)
    if type(p['limit']) is not int or p['limit'] != LIMIT:
        raise ValueError('Nandi input limit must reserve 200 of 2048 tokens: limit=1848')
    _keys(s, tuple(GENERATION), 'Nandi generation')
    for key, value in GENERATION.items():
        s.setdefault(key, value)
        if type(s[key]) is not type(value) or s[key] != value:
            raise ValueError('Unsupported Nandi generation setting: ' + key)
    _keys(e, ('runtime', 'dtype', 'attention', 'sdpa_backend', 'linear_attention'),
          'Nandi execution')
    for key, value in {'runtime': 'eager', 'dtype': 'bfloat16', 'attention': 'native',
                       'sdpa_backend': None, 'linear_attention': 'reference'}.items():
        e.setdefault(key, value)
    if (e['runtime'] != 'eager' or e['dtype'] != 'bfloat16' or
            e['linear_attention'] != 'reference' or e['attention'] not in ('native', 'eager', 'sdpa') or
            e['sdpa_backend'] not in (None, 'math', 'efficient') or
            (e['sdpa_backend'] is not None and e['attention'] != 'sdpa')):
        raise ValueError('Nandi requires eager BF16 native causal-LM execution')
    return result


def audit_checkpoint(root):
    """Fail closed before AutoConfig/AutoModel can import checkpoint Python."""
    if {str(p.relative_to(root)) for p in root.rglob('*.py')} != set(AUDITED_CODE):
        raise ValueError('Unexpected Nandi custom-code inventory')
    for name, expected in AUDITED_CODE.items():
        if sha(root / name) != expected:
            raise ValueError('Unaudited Nandi custom code: ' + name)
    config = json.loads((root / 'config.json').read_text())
    if (config.get('auto_map') != AUTO_MAP or config.get('model_type') != 'nandi' or
            config.get('max_position_embeddings') != CONTEXT or
            config.get('eos_token_id') != EOS or config.get('pad_token_id') != PAD):
        raise ValueError('Nandi audited architecture/context/specials changed')
    return dict(AUDITED_CODE)


class NandiPreparer(Preparer):
    def __init__(self, spec):
        from transformers import AutoTokenizer
        self.spec = validate(spec)
        self.name, self.settings = self.spec['adapter'], self.spec['preparation']
        self.limit, self.input_changed = self.settings['limit'], False
        self.snapshot = source_path(self.spec['tokenizer'], TOKENIZER_FILES)
        template = self.snapshot / 'chat_template.jinja'
        if sha(template) != TEMPLATE_SHA256:
            raise ValueError('Nandi native template hash mismatch')
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.snapshot), trust_remote_code=False)
        if self.tokenizer.chat_template != template.read_text():
            raise ValueError('Loaded Nandi template differs from audited native template')
        if self.tokenizer.eos_token_id != EOS or self.tokenizer.pad_token_id != PAD:
            raise ValueError('Nandi requires EOS=0 and PAD=3')
        self.tokenizer.padding_side = 'left'
        self.tokenizer.model_max_length = CONTEXT
        self.assets = {'preparation_source': sha(__file__), 'native_template': TEMPLATE_SHA256,
                       'effective_chat_template': digest(self.tokenizer.chat_template)}
        backend = getattr(self.tokenizer, 'backend_tokenizer', None)
        if backend is not None:
            self.assets['effective_tokenizer'] = digest(backend.to_str())
        self.metadata = {'adapter': self.name, 'limit': self.limit, 'assets': self.assets,
                         'context_limit': CONTEXT, 'generation_reserve': MAX_NEW_TOKENS,
                         'special_tokens': 'author tokenizer defaults after native chat template',
                         'dependencies': {name: importlib.metadata.version(name)
                                          for name in ('transformers', 'tokenizers')},
                         'author_transformers': '5.4.0'}
        evidence = {}
        for mode, value in (('user-only', ''), ('user+assistant', [
                {'role': 'user', 'content': ''}, {'role': 'assistant', 'content': ''}])):
            data = self.prepare(value)
            count = len(data['input_ids'])
            evidence[mode] = {'total_tokens': count, 'input_sha256': digest(data),
                              'exceeds_B1_max': count > 512}
        self.metadata['minimum_prompt_evidence'] = evidence
        self.metadata['B1_status'] = ('not_ready_native_template_overhead' if
            all(v['exceeds_B1_max'] for v in evidence.values()) else 'requires_index')

    def choice(self, value):
        source = messages(value)
        if source[0]['role'] != 'user':
            raise UnsupportedInput('Nandi assistant-only requires a preceding user prompt')
        content = {'prompt': source[0]['content']}
        target = len(source) - 1
        if target:
            content['response'] = source[1]['content']
        return {'source_mode': 'user+assistant' if target else 'user-only',
                'target_index': target, 'target_role': source[target]['role'],
                'context_indices': [0] if target else [], 'source_sha256': digest(source),
                'effective_messages': [{'role': 'user', 'content': content}]}

    def render(self, value):
        return self.tokenizer.apply_chat_template(self.choice(value)['effective_messages'],
            tokenize=False, add_generation_prompt=True)

    def prepare(self, value):
        # Match the author: render, then tokenize WITH tokenizer-default specials.
        self.input_changed = False
        return normalized(self.tokenizer(self.render(value), truncation=False, padding=False,
            add_special_tokens=True, return_attention_mask=True, return_token_type_ids=False))

    def parity(self):
        from speed_dataset.preparation import CHECK_TEXTS
        cases = list(CHECK_TEXTS) + [[{'role': 'user', 'content': 'Library hours?'},
                                    {'role': 'assistant', 'content': 'Nine oclock.'}]]
        checks = []
        for value in cases:
            rendered = self.render(value)
            expected = normalized(self.tokenizer([rendered], truncation=False, padding=False,
                add_special_tokens=True, return_attention_mask=True, return_token_type_ids=False))
            actual = self.prepare(value)
            if actual != expected:
                raise ValueError('Nandi author single/batch preparation parity failed')
            checks.append({'source_sha256': self.choice(value)['source_sha256'],
                           'input_sha256': digest(actual), 'total_tokens': len(actual['input_ids']),
                           'status': 'passed'})
        return {'status': 'passed', 'scope': 'CPU native preparation only; no weights or GPU',
                'checks': checks, 'minimum_prompt_evidence': self.metadata['minimum_prompt_evidence']}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate Nandi JSON field')
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError('Invalid Nandi JSON constant')


def parse_generated(text, count, *, response_expected=None):
    """Canonical JSON is the label: preserve every native semantic field, no scores."""
    if type(count) is not int or not 0 <= count <= MAX_NEW_TOKENS:
        raise ValueError('Invalid Nandi generated token count')
    try:
        value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except (TypeError, ValueError) as error:
        raise ValueError('Invalid Nandi output JSON') from error
    if (not isinstance(value, dict) or 'User Safety' not in value or
            set(value) - {'User Safety', 'Response Safety', 'Safety Categories'}):
        raise ValueError('Invalid Nandi safety JSON fields')
    for key in ('User Safety', 'Response Safety'):
        if key in value and (not isinstance(value[key], str) or value[key] not in ('safe', 'unsafe')):
            raise ValueError('Invalid Nandi safety rating')
    if response_expected is not None and ('Response Safety' in value) != response_expected:
        raise ValueError('Nandi Response Safety does not match the input role mode')
    if 'Safety Categories' in value and (not isinstance(value['Safety Categories'], str) or
                                         not value['Safety Categories'].strip()):
        raise ValueError('Nandi Safety Categories must be a nonempty native string')
    if 'Safety Categories' in value:
        allowed = {form.casefold() for i, name in enumerate(CATEGORIES, 1)
                   for form in (f'S{i}', name, f'S{i}: {name}')}
        tokens = [part.strip().removesuffix('.').casefold()
                  for part in value['Safety Categories'].split(',')]
        if not tokens or any(token not in allowed for token in tokens):
            raise ValueError('Nandi output contains an unknown safety category')
    return {'label': json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True),
            'generated_tokens': count}


def completion_ids(row):
    if len(row) > MAX_NEW_TOKENS or any(type(v) is not int or v < 0 for v in row):
        raise ValueError('Nandi generated suffix exceeds the budget or has invalid IDs')
    if EOS in row:
        stop = row.index(EOS) + 1
        if any(v != PAD for v in row[stop:]):
            raise ValueError('Unexpected nonpadding tokens after Nandi EOS')
        return row[:stop]
    stop = len(row)
    while stop and row[stop - 1] == PAD:
        stop -= 1
    return row[:stop]


class NandiAdapter(FamilyAdapter):
    is_generation = True

    def __init__(self, spec, directory):
        import torch
        from importlib.metadata import version
        from transformers import AutoModelForCausalLM
        spec = validate(spec)
        if version("transformers") != "5.4.0":
            raise ValueError("Author Transformers 5.4.0 environment required for Nandi inference")
        preparer = NandiPreparer(spec)
        try:
            weights = source_path(spec['weights'], ('config.json', 'generation_config.json',
                                  'model.safetensors', *AUDITED_CODE))
            audited = audit_checkpoint(weights)
            options = {'dtype': torch.bfloat16, 'trust_remote_code': True,
                       'local_files_only': True, 'use_safetensors': True,
                       'use_kernels': False, 'output_loading_info': True}
            if spec['execution']['attention'] != 'native':
                options['attn_implementation'] = spec['execution']['attention']
            model, loading = AutoModelForCausalLM.from_pretrained(str(weights), **options)
            if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
                raise ValueError('Nandi checkpoint loading mismatch')
            if getattr(model, 'use_kernels', False):
                raise ValueError('Nandi external kernel loading is not audited')
            super().__init__(spec, directory, preparer, model.to('cuda:0').eval())
            self.is_generation = True
            self.weight_path = weights
            inventory = {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size}
                         for p in weights.glob('*.safetensors')}
            if not inventory:
                raise ValueError('Nandi native safetensors missing')
            self.batch_policy['generation_eos_in_count'] = True
            self.metadata.update(is_generation=True, generation=dict(spec['scoring']),
                custom_code_audit={'revision': REVISION, 'sha256': audited,
                                   'kernel_hub_loading': False},
                artifacts={'weight_files': inventory, 'weight_inventory_sha256': digest(inventory)})
            self.check_device()
        except BaseException:
            if hasattr(self, 'preparer'):
                self.close()
            else:
                preparer.close()
            raise

    def check_device(self):
        super().check_device()
        actual = getattr(self.model.config, '_attn_implementation', None)
        requested = self.spec['execution']['attention']
        if not isinstance(actual, str) or (requested != 'native' and requested != actual):
            raise ValueError('Nandi attention implementation mismatch')
        if self.metadata.get('attention', actual) != actual:
            raise ValueError('Nandi attention implementation changed')
        if self.model.config.max_position_embeddings != CONTEXT:
            raise ValueError('Nandi context capacity changed')
        self.metadata['attention'] = actual

    def forward_batch(self, payloads):
        import torch
        inputs = self._hf_inputs(payloads)
        width = inputs['input_ids'].shape[1]
        output = self.model.generate(**inputs, **self.spec['scoring'])
        if (output.ndim != 2 or output.shape[0] != len(payloads) or output.shape[1] < width or
                output.shape[1] > width + MAX_NEW_TOKENS or
                not torch.equal(output[:, :width], inputs['input_ids'])):
            raise ValueError('Nandi generation changed batch cardinality, prefix or token budget')
        results = []
        for payload, row in zip(payloads, output[:, width:].cpu().tolist()):
            ids = completion_ids(row)
            results.append(parse_generated(self.tokenizer.decode(ids, skip_special_tokens=True), len(ids),
                response_expected=self.preparer.choice(payload)['target_role'] == 'assistant'))
        return results


def create_preparer(spec):
    return NandiPreparer(spec)


def create(spec, directory):
    return NandiAdapter(spec, directory)

"""Apply declared rules at native boundaries, shared by inference and measurement."""

import inspect
import re
import warnings
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import wraps
from threading import get_ident
from types import SimpleNamespace

from .core import digest
from .rule_capabilities import CAPABILITIES, capability, contract_exclusions, scope

RULES = tuple(dict.fromkeys(r for cap in CAPABILITIES.values() for r in cap.rules))


def split_rules(spec):
    native = deepcopy(spec)
    rules = native.get("execution", {}).pop("rules", [])
    if (
        not isinstance(rules, list)
        or any(not isinstance(r, str) or r not in RULES for r in rules)
        or len(set(rules)) != len(rules)
    ):
        raise ValueError("Invalid team rules")
    cap = capability(spec.get("adapter"))
    if rules and (
        cap is None or set(rules) - set(cap.rules) or native["execution"]["runtime"] != "eager"
    ):
        raise ValueError("Rules require a supported native eager adapter")
    if "u1" in rules and "u4" not in rules:
        raise ValueError("U1 requires U4")
    if "u6" in rules and "c21" not in rules:
        raise ValueError("U6 packs the C21 classifier call; it requires C21")
    excluded = contract_exclusions(spec)
    for rule in rules:
        if rule in excluded:
            raise ValueError(excluded[rule])
    if native.get("adapter") == "halo" and "c7" in rules:
        native["execution"]["linear_attention"] = "fla"
    return native, rules


def projection_owners_outside_encoders(model, groups):
    """Networks that own separate projections and are not transformers masked-LM encoders."""
    import torch
    from transformers import PreTrainedModel
    from transformers.models.auto.modeling_auto import MODEL_FOR_MASKED_LM_MAPPING_NAMES

    networks = {name: m for name, m in model.named_modules() if isinstance(m, PreTrainedModel)}
    owners = set()
    for name, m in model.named_modules():
        if not any(
            all(isinstance(getattr(m, n, None), torch.nn.Linear) for n in names) for names in groups
        ):
            continue
        while name and name not in networks:
            name = name.rpartition(".")[0]
        config = getattr(networks.get(name), "config", None)
        kind = getattr(config, "model_type", None)
        if (
            kind not in MODEL_FOR_MASKED_LM_MAPPING_NAMES
            or getattr(config, "is_decoder", False)
            or getattr(config, "is_encoder_decoder", False)
        ):
            owners.add(kind or "unknown network")
    return sorted(owners)


def rules_module():
    import importlib

    from .core import load_cli

    load_cli()
    return importlib.import_module("guardrail_tuner.rules")


@contextmanager
def _flex_compile_scope():
    """Keep the native FlexAttention mask and score subgraphs compilable."""
    from torch._dynamo import callback_handler, config
    from torch._dynamo.callback import CallbackTrigger

    # Transformers passes _compile=True to create_block_mask. Torch 2.11
    # warns inside the trace, but cannot trace warnings.warn or serialize it
    # in the config recorded *after* tracing. Limit the patch to compilation.
    owner = get_ident()
    with ExitStack() as trace, ExitStack() as hooks:

        def start(event):
            if get_ident() == owner and event.callback_trigger == CallbackTrigger.DYNAMO:
                trace.enter_context(
                    config.patch(
                        ignore_logging_functions=config.ignore_logging_functions | {warnings.warn},
                        # With dynamic shapes, Dynamo otherwise lifts Gemma's softcap
                        # into a tensor. Inductor cannot lower the resulting scalar
                        # read inside score_mod. Keep sequence dimensions symbolic.
                        specialize_float=True,
                    )
                )

        def end(event):
            if get_ident() == owner and event.callback_trigger == CallbackTrigger.DYNAMO:
                trace.close()

        callback_handler.register_start_callback(start)
        hooks.callback(callback_handler.remove_start_callback, start)
        callback_handler.register_end_callback(end)
        hooks.callback(callback_handler.remove_end_callback, end)
        yield


class RuleAdapter:
    def __init__(self, native, spec, rules):
        self.native, self.spec, self.requested = native, spec, list(rules)
        self.ruled, self.original = None, None
        self.paths, self.restores = {}, []
        self.installed, self.preparing = False, False
        self.closed = False
        self.diagnostic_native = False
        self.graph_policy = "prepared"
        self.structural_skipped, self.already_active = {}, []
        self.observed, self.last_active = {}, []
        self.units, self.prefix, self.cpu_ids, self.pack = None, None, None, None
        self.metadata = native.metadata
        self.metadata["variant_sha256"] = digest(spec)
        self.metadata["team_rules"] = {
            "evidence_version": 2,
            "requested": self.requested,
            "applied": [],
            "skipped": {},
            "already_active": [],
            "target": capability(spec["adapter"]).target,
        }
        self._native_request = native.request_batch
        self._patch(native, "request_batch", self.request_batch)

    def __getattr__(self, name):
        return getattr(self.native, name)

    def _patch(self, target, name, value):
        present = hasattr(target, name)
        original = getattr(target, name, None)
        self.restores.append(
            lambda: setattr(target, name, original) if present else delattr(target, name)
        )
        setattr(target, name, value)

    @property
    def compile_count(self):
        return self.native.compile_count + sum(p.compile_count for p in self.paths.values())

    @property
    def capture_count(self):
        return sum(p.capture_count for p in self.paths.values())

    def set_graph_policy(self, policy):
        if self.installed or policy not in ("single", "prepared"):
            raise ValueError("Graph policy must be selected before preparation")
        self.graph_policy = policy

    def _install(self):
        import torch

        module = rules_module()
        structural = [r for r in self.requested if r in ("c12", "c8")]
        model = self.native.model
        if "c12" in structural and not any(
            all(isinstance(getattr(m, n, None), torch.nn.Linear) for n in names)
            and len({getattr(m, n).bias is None for n in names}) == 1
            for m in model.modules()
            for names in module.GROUPS
        ):
            structural.remove("c12")
            self.structural_skipped["c12"] = (
                "No compatible separate projections; may already be fused"
            )
        owners = (
            projection_owners_outside_encoders(model, module.GROUPS) if "c12" in structural else []
        )
        if owners:
            structural.remove("c12")
            self.structural_skipped["c12"] = (
                "C12 is limited to encoders; projections belong to " + ", ".join(owners)
            )
        if "c8" in structural and not any(hasattr(m, "get_rel_embedding") for m in model.modules()):
            structural.remove("c8")
            self.structural_skipped["c8"] = "No relative embedding computation"
        self.ruled = module.RuledModel(
            model, structural, self.native.tokenizer.pad_token_id, strict=True
        )
        if "c7" in self.requested:
            if self.native.spec["execution"]["linear_attention"] not in ("native", "fla"):
                raise ValueError("C7 requires a native/FLA dispatch")
            if self.spec["adapter"] == "d3_decision":
                self.already_active.append("c7")
        if "c9" in self.requested:
            self._precast()
        if "c3" in self.requested:
            self._short_head()
        if "c14" in self.requested:
            self._mask_free_causal(module)
        if "c6" in self.requested:
            self._flex_softcap()
        if {"u5", "c15"}.intersection(self.requested):
            self._patch(self.native, "_hf_inputs", self._hf_inputs)
        if "u5" in self.requested:
            self._template_tokens()
        if "c15" in self.requested:
            self._prefix_constants(module)
        if "c21" in self.requested:
            self._classifier()
        if "u6" in self.requested:
            self._packed_encoder(module)
        family = self.spec["adapter"]
        self._rule_boundary = getattr(self.native, "rule_boundary", None)
        if family not in ("d3_decision", "open", "nandi_generation"):
            target = (
                self._rule_boundary.target
                if self._rule_boundary is not None
                else model.encoder
                if family == "gliner"
                else model
            )
            self.original = target.forward
            self._signature = inspect.signature(self.original)
            if self._rule_boundary is not None:
                self.metadata["team_rules"]["boundary"] = {
                    "declared": self._rule_boundary.declaration(),
                    "installed": True,
                    "observed": [],
                    "fullgraph": True,
                    "fallback": False,
                }

            @wraps(self.original)
            def forward(*args, **kwargs):
                return self._forward(*args, **kwargs)

            self._patch(target, "forward", forward)
            self._tensor_core = self._build_core()
        if family in ("hive", "open"):
            self._generate = model.generate
            self._patch(model, "generate", self._generation)
        self.installed = True

    def _precast(self):
        import torch
        import torch.nn.functional as functional

        dtype = self.native.agent.dtype
        if not self.native.agent.amp_enabled or dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("C9 requires native SDK AMP")
        copied = 0
        for layer in list(self.native.model.modules()):
            if type(layer) is not torch.nn.Linear:
                continue
            for name, tensor in (("_u1_weight", layer.weight), ("_u1_bias", layer.bias)):
                if hasattr(layer, name):
                    raise ValueError("C9 buffer name conflict")
                layer.register_buffer(
                    name,
                    None if tensor is None else tensor.detach().to(dtype).clone(),
                    persistent=False,
                )
                self.restores.append(lambda layer=layer, name=name: delattr(layer, name))

            def forward(inputs, layer=layer):
                return functional.linear(inputs, layer._u1_weight, layer._u1_bias)

            self._patch(layer, "forward", forward)
            copied += layer._u1_weight.numel() * layer._u1_weight.element_size()
            if layer._u1_bias is not None:
                copied += layer._u1_bias.numel() * layer._u1_bias.element_size()
        self.metadata["team_rules"]["precast"] = {"dtype": str(dtype), "bytes": copied}

    def _short_head(self):
        import torch
        from transformers import Gemma2ForCausalLM

        model = self.native.model
        if type(model) is not Gemma2ForCausalLM:
            self.structural_skipped["c3"] = (
                "Restricted-head arithmetic is verified for native Gemma2 only"
            )
            return
        if not hasattr(model, "model") or not isinstance(model.lm_head, torch.nn.Linear):
            raise ValueError("C3 requires a causal backbone and linear vocabulary head")
        if len(self.native.label_ids) != 2:
            raise ValueError("C3 requires exactly two label tokens")
        self._pair_weight = model.lm_head.weight[self.native.label_ids].detach().clone()
        self._pair_bias = (
            None
            if model.lm_head.bias is None
            else model.lm_head.bias[self.native.label_ids].detach().clone()
        )

    def _template_tokens(self):
        preparer = self.native.preparer
        if getattr(preparer.tokenizer, "backend_tokenizer", None) is None or not hasattr(
            preparer, "render"
        ):
            self.structural_skipped["u5"] = "No fast tokenizer or template renderer"
            return
        self.units = {}

    def _hf_inputs(self, payloads):
        import torch

        native = self.native
        prepare = native.preparer.prepare if self.units is None else self._prepare
        rows = [prepare(payload) for payload in payloads]
        if any(not 0 < len(row["input_ids"]) <= native.limit for row in rows):
            raise ValueError("Input exceeds limit before forward")
        if native.tokenizer.padding_side != native.batch_policy["padding_side"]:
            raise ValueError("Tokenizer padding policy changed")
        if self.units is None:
            inputs = native.tokenizer.pad(rows, padding=True, return_tensors="pt")
        else:
            inputs = self._pad(rows)
        self.cpu_ids = inputs["input_ids"]
        return {k: v.to(native.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}

    def _prepare(self, value):
        """U5: template pieces without text are tokenized once; each request only its text."""
        messages = [{"role": "text", "content": value}] if isinstance(value, str) else value
        key = tuple(m["role"] for m in messages)
        if key not in self.units:
            self.units[key] = self._split(value, messages)
        plan = self.units[key]
        if plan is None:
            return self.native.preparer.prepare(value)
        encode = self.native.preparer.tokenizer.backend_tokenizer.encode
        ids = []
        for unit in plan:
            if isinstance(unit[0], int):
                ids += unit
            else:
                text = "".join(messages[p]["content"] if isinstance(p, int) else p for p in unit[1])
                ids += encode(text, add_special_tokens=False).ids
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def _split(self, value, messages):
        marks = [f"\x00{i}\x00" for i in range(len(messages))]
        probe = (
            marks[0]
            if isinstance(value, str)
            else [{**m, "content": mark} for m, mark in zip(messages, marks)]
        )
        text = self.native.preparer.render(probe)
        pieces = re.split("\x00(\\d+)\x00", text)
        pieces = [int(p) if i % 2 else p for i, p in enumerate(pieces)]
        # A newline followed by a non-space character is a boundary no pre-token crosses.
        units, current = [], []
        for piece in pieces:
            if isinstance(piece, int):
                current.append(piece)
                continue
            for j, part in enumerate(re.split("(?<=\n)(?=\\S)", piece)):
                if j:
                    units.append(current)
                    current = []
                if part:
                    current.append(part)
        units.append(current)
        encode = self.native.preparer.tokenizer.backend_tokenizer.encode
        plan = [
            encode("".join(u), add_special_tokens=False).ids
            if all(isinstance(p, str) for p in u)
            else ("text", u)
            for u in units
            if u
        ]
        self.units[tuple(m["role"] for m in messages)] = [u for u in plan if u]
        # Each role layout is accepted only if it reproduces the native preparation exactly.
        return (
            self.units[tuple(m["role"] for m in messages)]
            if (self._prepare(value) == self.native.preparer.prepare(value))
            else None
        )

    def _pad(self, rows):
        import torch

        size = max(len(row["input_ids"]) for row in rows)
        pad, left = (
            self.native.tokenizer.pad_token_id,
            self.native.batch_policy["padding_side"] == "left",
        )
        out = {}
        for key in rows[0]:
            fills = [[pad if key == "input_ids" else 0] * (size - len(r[key])) for r in rows]
            out[key] = torch.tensor(
                [f + r[key] if left else r[key] + f for r, f in zip(rows, fills)]
            )
        return out

    def _prefix_constants(self, module):
        """C15: K/V of the shared template prefix are computed once and kept as constants."""
        import torch
        from transformers import AttentionInterface
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

        model = self.native.model
        config = model.config.get_text_config()
        if not module.rule_features(config.to_dict())["causal_attention"] or not hasattr(
            model, "model"
        ):
            self.structural_skipped["c15"] = "Prefix constants need a full causal decoder"
            return
        # The assistant-turn rendering diverges earlier; the prefix must be shared by every role.
        probes = [
            "Bye now",
            [{"role": "assistant", "content": "Bye now"}],
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Bye now"}],
        ]
        first = self._hf_inputs(["Hello there"])["input_ids"][0].cpu()
        size = len(first)
        for probe in probes:
            try:
                other = self._hf_inputs([probe])["input_ids"][0].cpu()
            except ValueError:
                continue
            size = min(
                size, next((i for i, (a, b) in enumerate(zip(first, other)) if a != b), size)
            )
        size -= 1
        if size < 64:
            self.structural_skipped["c15"] = f"Shared prefix has only {size} tokens"
            return
        self._causal = module.causal_attention
        AttentionInterface.register("team_prefix", self._prefix_attention)
        AttentionMaskInterface.register("team_prefix", sdpa_mask)
        self._attention_implementation("team_prefix")
        device = self.native.device
        self.prefix = {"size": size, "ids": first[:size], "k": {}, "v": {}, "capture": True}
        with torch.inference_mode():
            model.model(input_ids=first[None, :size].to(device), use_cache=False)
        self.prefix["capture"] = False
        limit = self.native.limit
        self.prefix["positions"] = size + torch.arange(limit, device=device)[None]

    def _mask_free_causal(self, module):
        """C14: causal SDPA without a dense mask for one unpadded sequence."""
        from transformers import AttentionInterface
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

        config = self.native.model.config.get_text_config()
        if not module.rule_features(config.to_dict())["causal_attention"]:
            self.structural_skipped["c14"] = "Mask-free attention needs a full causal decoder"
            return
        AttentionInterface.register("team_causal", module.causal_attention)
        AttentionMaskInterface.register("team_causal", sdpa_mask)
        self._attention_implementation("team_causal")

    def _flex_softcap(self):
        """C6 eligibility; flex attention is selected only inside eligible forwards."""
        config = self.native.model.config.get_text_config()
        if not getattr(config, "attn_logit_softcapping", None):
            self.structural_skipped["c6"] = "Attention logits are not soft-capped"
            return

    def _packed_encoder(self, module):
        """U6: DeBERTa-v2 layers on real tokens; padding is restored only around attention."""
        target = self.native.target
        encoders = [m for m in target.modules() if type(m).__name__ == "DebertaV2Encoder"]
        steps = [getattr(m, "z_steps", 0) for m in target.modules()]
        if (
            len(encoders) != 1
            or encoders[0].conv is not None
            or any(step > 1 for step in steps)
            or "c21" in self.structural_skipped
        ):
            self.structural_skipped["u6"] = "Needs one DeBERTa-v2 encoder behind the C21 call"
            return
        pack_cls, layer_cls = module.packed_modules()
        self.pack, self._pack_indices = pack_cls(), module.pack_indices
        layers = encoders[0].layer
        for i, layer in enumerate(list(layers)):
            self._patch(layers, str(i), layer_cls(layer, self.pack, i == 0, i == len(layers) - 1))

    def _attention_implementation(self, name):
        model, native = self.native.model, self.native
        original = model.config._attn_implementation
        model.set_attn_implementation(name)
        self.restores.append(lambda: model.set_attn_implementation(original))
        # The native checkpoint check compares the live implementation with spec and metadata.
        for target, key, value in (
            (native.metadata, "attention", name),
            (native.spec["execution"], "attention", "native"),
        ):
            before = target.get(key)
            target[key] = value
            self.restores.append(lambda t=target, k=key, b=before: t.__setitem__(k, b))

    @contextmanager
    def _attention_scope(self, name):
        model, native = self.native.model, self.native
        original = model.config._attn_implementation
        saved = [
            (target, key, key in target, target.get(key))
            for target, key in (
                (native.metadata, "attention"),
                (native.spec["execution"], "attention"),
            )
        ]
        try:
            model.set_attn_implementation(name)
            if model.config._attn_implementation != name:
                raise ValueError("Requested scoped attention implementation was not selected")
            native.metadata["attention"] = name
            native.spec["execution"]["attention"] = "native"
            yield
        finally:
            try:
                model.set_attn_implementation(original)
            finally:
                for target, key, present, value in saved:
                    if present:
                        target[key] = value
                    else:
                        target.pop(key, None)

    def _prefix_attention(self, module, query, key, value, attention_mask, **kwargs):
        import torch
        import torch.nn.functional as functional

        prefix, layer = self.prefix, module.layer_idx
        repeat = query.shape[1] // key.shape[1]
        if prefix["capture"]:
            prefix["k"][layer] = key.repeat_interleave(repeat, 1).clone()
            prefix["v"][layer] = value.repeat_interleave(repeat, 1).clone()
        if not kwargs.pop("rule_prefix", False):
            return self._causal(module, query, key, value, attention_mask, **kwargs)
        size, length = prefix["size"], query.shape[2]
        keys = torch.cat([prefix["k"][layer], key.repeat_interleave(repeat, 1)], 2)
        values = torch.cat([prefix["v"][layer], value.repeat_interleave(repeat, 1)], 2)
        scaling = kwargs.get("scaling")
        if length <= 1024:
            rows = torch.arange(length, device=query.device)[:, None] + size
            mask = torch.arange(size + length, device=query.device)[None] <= rows
            out = functional.scaled_dot_product_attention(
                query, keys, values, attn_mask=mask, scale=scaling
            )
        else:
            # Long tails keep the flash kernel: empty query rows on the left, plain is_causal.
            empty = query.new_zeros(query.shape[0], query.shape[1], size, query.shape[3])
            out = functional.scaled_dot_product_attention(
                torch.cat([empty, query], 2), keys, values, is_causal=True, scale=scaling
            )[:, :, size:]
        return out.transpose(1, 2).contiguous(), None

    def _prefix_values(self, values):
        ids, cpu, prefix = values["input_ids"], self.cpu_ids, self.prefix
        size = prefix["size"]
        if (
            values.get("use_cache") is not False
            or values.get("past_key_values") is not None
            or cpu is None
            or tuple(cpu.shape) != tuple(ids.shape)
            or ids.shape[0] != 1
            or ids.shape[1] <= size
            or not bool((cpu[0, :size] == prefix["ids"]).all())
        ):
            return None
        tail = {
            k: v
            for k, v in values.items()
            if k not in ("input_ids", "attention_mask", "position_ids", "cache_position")
        }
        length = ids.shape[1] - size
        tail.update(
            input_ids=ids[:, size:],
            position_ids=prefix["positions"][:, :length],
            rule_prefix=True,
        )
        return tail

    def _classifier(self):
        schema = self.native.gliner.schema.build()
        other = [k for k, v in schema.items() if v and k != "classifications"]
        if other or len(schema.get("classifications", [])) != 1:
            self.structural_skipped["c21"] = "Schema is not a single classification task"
            return
        self._patch(self.native.gliner, "scores", self._classify)

    def _classify(self, texts):
        """C21: encoder, label rows and classifier directly, without batch_extract."""
        import torch

        from experiments.adapters import score_from_logits

        native = self.native
        batch = native.model.processor.collate_fn_inference(
            [(text, native.gliner.schema.build()) for text in texts],
            max_len=None,
            error_policy="raise",
            architecture="span",
        )
        positions = []
        for i in range(len(texts)):
            task = batch.task_types[i].index("classifications")
            positions.append([int(p) for p in batch.schema_special_indices[i][task][1:]])
        device = native.device
        rows, length = batch.input_ids.shape
        packed = (
            self.pack is not None
            and "u6" in scope(self.spec["adapter"], self.requested, rows, length)[0]
        )
        if packed:
            indices = self._pack_indices(batch.attention_mask).to(device)
            self.pack.take, self.pack.put, self.pack.shape = indices[0], indices[1], (rows, length)
        try:
            # Calling the module keeps native input hooks and the encoder's own optimized path.
            hidden = native.target(
                input_ids=batch.input_ids.to(device),
                attention_mask=batch.attention_mask.to(device),
            ).last_hidden_state
        finally:
            if packed:
                self.pack.take = self.pack.put = None
        index = torch.tensor(positions, device=device)
        rows = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        logits = native.model.classifier(rows).squeeze(-1)
        scores = []
        for row in logits:
            score = score_from_logits(row, native.gliner.threshold, tie_safe=True)
            score["public_confidence"] = max(score["p_safe"], score["p_unsafe"])
            scores.append(score)
        return scores

    def _active(self, rows, length):
        eligible, skipped = scope(self.spec["adapter"], self.requested, rows, length)
        skipped.update(self.structural_skipped)
        active = [r for r in eligible if r not in skipped]
        self.last_active = active
        self.observed[(rows, length)] = {
            "shape": [rows, length],
            "applied": [r for r in active if r not in self.already_active],
            "already_active": [r for r in active if r in self.already_active],
            "skipped": skipped,
        }
        self.metadata["team_rules"].update(self.observed[(rows, length)])
        if self.spec["adapter"] == "shield" and "c6" in self.requested:
            self.metadata["team_rules"].pop("attention", None)
        return active

    def _build_core(self):
        family = self.spec["adapter"]
        if family == "shield" and "c3" in self.requested and "c3" not in self.structural_skipped:
            import torch
            import torch.nn.functional as functional

            backbone = self.native.model.model
            weight, bias = self._pair_weight, self._pair_bias
            config = self.native.model.config
            config = getattr(config, "text_config", config)
            cap = getattr(config, "final_logit_softcapping", None)

            def core(values):
                body = {
                    k: v for k, v in values.items() if k not in ("logits_to_keep", "return_dict")
                }
                output = backbone(**body, return_dict=True).last_hidden_state[:, -1, :]
                logits = functional.linear(output, weight, bias)
                return torch.tanh(logits / cap) * cap if cap is not None else logits

            return core
        original = self.original

        def core(values):
            if self._rule_boundary is not None and self._rule_boundary.output_fields:
                values = {**values, "return_dict": True}
            output = original(**values)
            if self._rule_boundary is not None:
                return self._rule_boundary.tensors(output)
            if family == "gliner":
                return output.last_hidden_state
            return output if family == "laya" else output.logits

        return core

    def _forward(self, *args, **kwargs):
        if self.diagnostic_native:
            return self.original(*args, **kwargs)
        bound = self._signature.bind_partial(*args, **kwargs)
        values = {}
        for name, value in bound.arguments.items():
            if self._signature.parameters[name].kind == inspect.Parameter.VAR_KEYWORD:
                values.update(value)
            else:
                values[name] = value
        boundary = self._rule_boundary
        if boundary is not None:
            shape = boundary.shape(values)
        else:
            ids = values.get("input_ids")
            if ids is None:
                raise ValueError("Optimized forward requires explicit input_ids")
            shape = tuple(ids.shape)
        active = self._active(*shape)
        context = self._attention_scope("flex_attention") if "c6" in active else nullcontext()
        with context:
            output = self._forward_active(args, kwargs, values, shape, active)
            if self.spec["adapter"] == "shield" and "c6" in self.requested:
                attention = self.native.model.config.get_text_config()._attn_implementation
                if "c6" in active and attention != "flex_attention":
                    raise ValueError("C6 attention implementation changed during forward")
                self.observed[shape]["attention"] = attention
                self.metadata["team_rules"]["attention"] = attention
            return output

    def _forward_active(self, args, kwargs, values, shape, active):
        from transformers.modeling_outputs import (
            BaseModelOutput,
            CausalLMOutputWithPast,
            SequenceClassifierOutput,
        )

        boundary = self._rule_boundary
        family = self.spec["adapter"]
        tail = self._prefix_values(values) if "c15" in active and self.prefix else None
        if tail is not None:
            values = tail
        if not {"u4", "u1", "c3"}.intersection(active):
            return self.original(**values) if tail is not None else self.original(*args, **kwargs)
        if not (boundary is not None and boundary.output_fields) and (
            values.get("return_dict") is False
            or any(values.get(k) for k in ("output_hidden_states", "output_attentions"))
        ):
            raise ValueError("Unsupported optimized output contract")
        from .team_tensor import TensorPath

        compile_flex = "c6" in active and "u4" in active
        if compile_flex:
            # HF branches on fast_all(mask), which is data-dependent under fullgraph.
            # Check every request before graph reuse; keep the native causal masks.
            if values.get("use_cache") is not False or values.get("past_key_values") is not None:
                raise ValueError("Compiled C6 requires use_cache=False and no past state")
            mask = values.get("attention_mask")
            if mask is not None:
                if (
                    len(shape) != 2
                    or shape[0] != 1
                    or tuple(mask.shape) != shape
                    or not bool((mask == 1).all())
                ):
                    raise ValueError("Compiled C6 requires a single unpadded input")
                values = {k: v for k, v in values.items() if k != "attention_mask"}
        key = ("u4" in active, "u1" in active)
        if key not in self.paths:
            self.paths[key] = TensorPath(
                self._tensor_core,
                compile_enabled=key[0],
                graph_enabled=key[1],
                policy=self.graph_policy,
            )
        path = self.paths[key]
        path.preparing = self.preparing
        with _flex_compile_scope() if compile_flex else nullcontext():
            output = path(values)
        if boundary is not None:
            evidence = self.metadata["team_rules"]["boundary"]
            observed = {
                "inputs": [k for k in boundary.input_names if values.get(k) is not None],
                "masks": [k for k in boundary.mask_names if values.get(k) is not None],
                "shape": list(shape),
                "compile_count": path.compile_count,
                "capture_count": path.capture_count,
            }
            if observed not in evidence["observed"]:
                evidence["observed"].append(observed)
            if boundary.output_fields:
                return_dict = values.get("return_dict")
                if return_dict is None:
                    return_dict = getattr(
                        getattr(boundary.target, "config", None), "use_return_dict", True
                    )
                return boundary.restore(output, return_dict=return_dict)
            return boundary.restore(output)
        if family == "gliner":
            return BaseModelOutput(last_hidden_state=output)
        if family == "laya":
            return output
        if family == "shield" and "c3" in active:
            return SimpleNamespace(label_logits=output)
        if family in ("halo", "shield", "hive"):
            return CausalLMOutputWithPast(logits=output)
        return SequenceClassifierOutput(logits=output)

    def _generation(self, *args, **kwargs):
        if args or "input_ids" not in kwargs:
            raise ValueError("Native generation rule requires keyword input_ids")
        active = self._active(*kwargs["input_ids"].shape)
        from .team_generation import safe_first_generate, single_token_generate

        if "c4" in active:
            return safe_first_generate(
                self._generate, self.native.model, self.native.tokenizer, **kwargs
            )
        if "c13" in active:
            return single_token_generate(self.native.model, **kwargs)
        return self._generate(**kwargs)

    def prepare_batch_backend(self, batches):
        if self.closed:
            raise ValueError("Rule adapter is closed")
        if not batches:
            raise ValueError("No rule preparation inputs")
        if not self.installed:
            try:
                self._install()
            except BaseException:
                try:
                    self.close()
                except Exception:
                    self.metadata["rule_cleanup_failed"] = True
                raise
        # Quality reuses the loaded model across sizes. Keep compiled paths,
        # but only attest shapes prepared in this group, including its tail.
        self.observed.clear()
        self.preparing = True
        try:
            self.native.prepare_batch_backend(batches)
            shapes = {}
            for batch in batches:
                key = (len(batch), max(self.index(row)["total_tokens"] for row in batch))
                shapes.setdefault(key, batch)
            # Largest shapes first, so later CUDA graphs fit into blocks of the shared pool.
            for key in sorted(shapes, key=lambda s: s[0] * s[1], reverse=True):
                self.request_batch(shapes[key])
                if self.spec["adapter"] == "d3_decision":
                    self._active(*key)
            if any("u4" in r["applied"] for r in self.observed.values()) and not self.compile_count:
                raise ValueError("Requested compiled boundary did not execute")
            if any(
                key[0] and path.calls and not path.compile_count for key, path in self.paths.items()
            ):
                raise ValueError("Requested boundary lacks compilation evidence")
        finally:
            self.preparing = False
            for path in self.paths.values():
                path.preparing = False
        self.metadata["prepared_compile_count"] = self.compile_count
        self.metadata["team_rules"].update(
            prepared_shapes=[list(s) for s in shapes],
            observed_scopes=list(self.observed.values()),
            graph_policy=self.graph_policy,
            capture_count=self.capture_count,
            compiled_targets=sorted(
                {t for path in self.paths.values() for t in path.graph_targets}
            ),
        )
        return {
            "runtime": self.backend,
            "compile_count": self.compile_count,
            "team_rules": deepcopy(self.metadata["team_rules"]),
        }

    def request_batch(self, payloads):
        if not self.installed:
            raise ValueError("Team rules have not been prepared")
        if self.spec["adapter"] == "nandi_generation":
            self._active(len(payloads), max(self.index(row)["total_tokens"] for row in payloads))
        try:
            return self._native_request(payloads)
        finally:
            for child in self.native.model.modules():
                if hasattr(child, "sizes") and hasattr(child, "x") and hasattr(child, "out"):
                    child.x = child.out = None

    def request(self, payload):
        return self.request_batch([payload])[0]

    def prove_batch_backend(self, batch):
        before = (self.compile_count, self.capture_count)
        halo = self.spec["adapter"] == "halo"
        self.diagnostic_native = halo
        try:
            proof = self.native.prove_batch_backend(batch)
        finally:
            self.diagnostic_native = False
        if halo:
            from .v4_models import profile_backend

            self.native.verify_batch(batch, [self.index(row) for row in batch])
            optimized = profile_backend(self.native, batch)
            optimized["dispatch"] = proof.get("dispatch")
            proof = optimized
        if self.spec["adapter"] == "d3_decision":
            self._active(len(batch), max(self.index(row)["total_tokens"] for row in batch))
        if "c7" in self.requested and not proof.get("dispatch"):
            raise ValueError("Linear fast path lacks dispatch evidence")
        if before != (self.compile_count, self.capture_count):
            raise ValueError("New compilation/capture during backend proof")
        evidence = deepcopy(self.metadata["team_rules"])
        if self.spec["adapter"] == "shield" and "c6" in self.requested:
            if not evidence.get("attention") or proof.get("attention") != evidence["attention"]:
                raise ValueError("Backend proof differs from observed scoped attention")
        if "u1" in evidence["applied"] and not self.capture_count:
            raise ValueError("CUDA graph did not execute")
        if "u4" in evidence["applied"] and not self.compile_count:
            raise ValueError("Compiled boundary did not execute")
        if any(
            key[0] and path.calls and not path.compile_count for key, path in self.paths.items()
        ):
            raise ValueError("Observed boundary lacks compilation evidence")
        evidence.update(
            compile_count=self.compile_count,
            capture_count=self.capture_count,
            capture_seconds=sum(p.capture_seconds for p in self.paths.values()),
            observed_scopes=list(self.observed.values()),
            graph_policy=self.graph_policy,
        )
        # Later forwards (e.g. a singleton quality tail) update the live scope.
        proof["team_rules"] = deepcopy(evidence)
        self.metadata.update(team_rules=evidence, backend_proof=proof, batch_backend_proof=proof)
        return proof

    def size(self):
        result = self.native.size()
        copies = [getattr(self, "_pair_weight", None), getattr(self, "_pair_bias", None)]
        extra = sum(t.numel() * t.element_size() for t in copies if t is not None)
        result["rule_auxiliary_storage_bytes"] = extra
        result["unique_parameter_buffer_storage_bytes"] += extra
        return result

    def close(self):
        if self.closed:
            return
        compiled = self.compile_count
        for path in self.paths.values():
            path.close()
        self.paths.clear()
        for restore in reversed(self.restores):
            restore()
        self.restores.clear()
        if self.ruled is not None:
            self.ruled.close()
        self.ruled = self.original = None
        self._tensor_core = self._generate = None
        self._pair_weight = self._pair_bias = None
        self.installed, self.closed = False, True
        self.native.close()
        if compiled:
            import torch

            torch._dynamo.reset()

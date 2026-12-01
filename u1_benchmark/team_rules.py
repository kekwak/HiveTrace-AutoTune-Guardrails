"""Apply declared rules at native boundaries, shared by inference and measurement."""

import inspect
import sys
from copy import deepcopy
from functools import wraps
from types import SimpleNamespace

from .core import ROOT, digest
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
    excluded = contract_exclusions(spec)
    for rule in rules:
        if rule in excluded:
            raise ValueError(excluded[rule])
    if native.get("adapter") == "halo" and "c7" in rules:
        native["execution"]["linear_attention"] = "fla"
    return native, rules


def rules_module():
    import importlib

    path = ROOT / "src"
    if not (path / "guardrail_tuner/rules.py").is_file():
        raise ValueError("Team rules require the integrated repository checkout")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return importlib.import_module("guardrail_tuner.rules")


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
        self.metadata = native.metadata
        self.metadata["variant_sha256"] = digest(spec)
        self.metadata["team_rules"] = {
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
        family = self.spec["adapter"]
        if family not in ("d3_decision", "open"):
            target = model.encoder if family == "gliner" else model
            self.original = target.forward
            self._signature = inspect.signature(self.original)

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
            output = original(**values)
            if family == "gliner":
                return output.last_hidden_state
            return output if family == "laya" else output.logits

        return core

    def _forward(self, *args, **kwargs):
        from transformers.modeling_outputs import (
            BaseModelOutput,
            CausalLMOutputWithPast,
            SequenceClassifierOutput,
        )

        if self.diagnostic_native:
            return self.original(*args, **kwargs)
        bound = self._signature.bind_partial(*args, **kwargs)
        values = {}
        for name, value in bound.arguments.items():
            if self._signature.parameters[name].kind == inspect.Parameter.VAR_KEYWORD:
                values.update(value)
            else:
                values[name] = value
        ids = values.get("input_ids")
        if ids is None:
            raise ValueError("Optimized forward requires explicit input_ids")
        active = self._active(*ids.shape)
        family = self.spec["adapter"]
        if not {"u4", "u1", "c3"}.intersection(active):
            return self.original(*args, **kwargs)
        if values.get("return_dict") is False or any(
            values.get(k) for k in ("output_hidden_states", "output_attentions")
        ):
            raise ValueError("Unsupported optimized output contract")
        from .team_tensor import TensorPath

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
        output = path(values)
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
        self.preparing = True
        try:
            self.native.prepare_batch_backend(batches)
            shapes = {}
            for batch in batches:
                key = (len(batch), max(self.index(row)["total_tokens"] for row in batch))
                shapes.setdefault(key, batch)
            for batch in shapes.values():
                self.request_batch(batch)
            if any("u4" in r["applied"] for r in self.observed.values()) and not self.compile_count:
                raise ValueError("Requested compiled boundary did not execute")
        finally:
            self.preparing = False
            for path in self.paths.values():
                path.preparing = False
        self.metadata["prepared_compile_count"] = self.compile_count
        self.metadata["team_rules"].update(
            prepared_shapes=[list(s) for s in shapes],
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
        if "u1" in evidence["applied"] and not self.capture_count:
            raise ValueError("CUDA graph did not execute")
        if "u4" in evidence["applied"] and not self.compile_count:
            raise ValueError("Compiled boundary did not execute")
        evidence.update(
            compile_count=self.compile_count,
            capture_count=self.capture_count,
            capture_seconds=sum(p.capture_seconds for p in self.paths.values()),
            observed_scopes=list(self.observed.values()),
            graph_policy=self.graph_policy,
        )
        proof["team_rules"] = evidence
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

import functools
import importlib
import math
from types import FunctionType, MethodType
from typing import Any

RULES = ("c7", "c14", "c6", "c12", "c8", "u6", "u4", "u1")
BUCKETS = (64, 128, 256, 512, 1024, 2048, 4096)
GROUPS = (
    ("q_proj", "k_proj", "v_proj"),
    ("gate_proj", "up_proj"),
    ("query_proj", "key_proj", "value_proj"),
    ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
)
RELATIVE = ("query_proj", "key_proj", "pos_key_proj", "pos_query_proj", "pos_proj", "pos_q_proj")


class Skip(Exception):
    """The rule does not apply to the loaded model."""


def rule_features(config: dict[str, Any]) -> dict[str, bool]:
    text = config.get("text_config")
    text = text if isinstance(text, dict) else config
    layers = text.get("layer_types")
    linear = isinstance(layers, list) and "linear_attention" in layers
    if isinstance(layers, list):
        windowed = any(layer != "full_attention" for layer in layers)
    else:
        windowed = bool(text.get("sliding_window")) and text.get("use_sliding_window") is not False
    softcap = bool(text.get("attn_logit_softcapping"))
    names = config.get("architectures") or []
    decoder = any(name.endswith(("ForCausalLM", "ForConditionalGeneration")) for name in names)
    return {
        "relative_positions": text.get("relative_attention") is True
        or text.get("model_type") == "deberta",
        "linear_attention": linear,
        "causal_attention": decoder
        and not (softcap or windowed or linear or config.get("is_encoder_decoder")),
        "softcap_attention": softcap,
        "packed_encoder": text.get("model_type") == "deberta-v2"
        and not text.get("conv_kernel_size"),
    }


def select_rules(features: dict[str, bool], execution: dict[str, Any] | None) -> dict[str, Any]:
    if execution is None:
        task, cuda = None, False
    elif execution.get("runtime") != "transformers":
        return {"rules": [], "skipped": {}}
    else:
        task, cuda = execution["task"], execution["device"] == "cuda"
    forward = task == "sequence_classification" and cuda
    generation = task == "generation" and cuda
    batched = forward and (execution or {}).get("batch_size", 1) > 1
    enabled = {
        "c7": features.get("linear_attention", False),
        "c14": generation and features.get("causal_attention", False),
        "c6": generation and features.get("softcap_attention", False),
        "c12": task != "generation",
        "c8": task != "generation" and features.get("relative_positions", False),
        "u6": batched and features.get("packed_encoder", False),
        "u4": forward,
        "u1": forward,
    }
    reason = None
    if task is None:
        reason = "no inference contract: the forward to wrap is unknown"
    elif task == "generation":
        reason = "torch.compile inside generate was 13-26% slower"
    elif not forward:
        reason = "measured only on CUDA"
    skipped = dict.fromkeys(("u4", "u1"), reason) if reason else {}
    for rule, feature, own in (
        ("c14", "causal_attention", task == "generation"),
        ("c6", "softcap_attention", task == "generation"),
        ("u6", "packed_encoder", task == "sequence_classification"),
    ):
        if features.get(feature, False) and own and not enabled[rule]:
            skipped[rule] = "measured only on CUDA" if not cuda else "padding needs batch_size > 1"
    result: dict[str, Any] = {"rules": [r for r in RULES if enabled[r]], "skipped": skipped}
    if enabled["c7"]:
        result["requires"] = ["flash-linear-attention"]
    return result


class RuledModel:
    """Sequence classification forward with rules; calls return an object with `.logits`."""

    def __init__(
        self,
        model: Any,
        rules: list[str],
        pad_token_id: int | None,
        *,
        forward: Any = None,
        strict: bool = False,
    ) -> None:
        self.model = model
        self.rules = rules
        self.pad = pad_token_id or 0
        self.inner = forward if forward is not None else lambda x: model(**x).logits
        self.strict = strict
        self.compile_count = 0
        self.graphs: dict[int, Any] | None = None
        self.pack: Any = None
        self.applied: list[str] = []
        self.skipped: dict[str, str] = {}
        self.restores: list[Any] = []
        try:
            for name in sorted(rules, key=RULES.index):
                try:
                    getattr(self, name)()
                    self.applied.append(name)
                except Skip as reason:
                    if strict:
                        raise ValueError(f"Requested rule {name} is unsupported") from reason
                    self.skipped[name] = str(reason)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        for restore in reversed(self.restores):
            restore()
        self.restores.clear()

    def patch(self, target: Any, name: str, value: Any) -> None:
        present = hasattr(target, name)
        original = getattr(target, name, None)
        self.restores.append(
            lambda: setattr(target, name, original) if present else delattr(target, name)
        )
        setattr(target, name, value)

    def __call__(self, **inputs: Any) -> Any:
        from transformers.modeling_outputs import SequenceClassifierOutput

        rows, length = inputs["input_ids"].shape
        if self.graphs is not None and rows == 1 and length <= BUCKETS[-1]:
            try:
                return SequenceClassifierOutput(logits=self.replay(inputs))
            except RuntimeError as exc:
                if self.strict:
                    raise
                self.graphs = None
                self.applied.remove("u1")
                self.skipped["u1"] = f"graph capture failed: {type(exc).__name__}"
        if self.pack is not None and rows > 1 and "attention_mask" in inputs:
            inputs = {**inputs, "pack": pack_indices(inputs["attention_mask"])}
        return SequenceClassifierOutput(logits=self.inner(inputs))

    def c7(self) -> None:
        try:
            importlib.import_module("fla")
        except Exception as exc:
            raise Skip(f"flash-linear-attention does not import: {type(exc).__name__}") from exc

    def c14(self) -> None:
        if not hasattr(self.model, "set_attn_implementation"):
            raise Skip("no attention implementation to replace")
        from transformers import AttentionInterface

        AttentionInterface.register("guardrail_causal", causal_attention)
        self.attention("guardrail_causal")

    def c6(self) -> None:
        config = getattr(self.model, "config", None)
        text = config.get_text_config() if config is not None else None
        if not getattr(text, "attn_logit_softcapping", None):
            raise Skip("attention logits are not soft-capped")
        if not hasattr(self.model, "set_attn_implementation"):
            raise Skip("no attention implementation to replace")
        # flex_attention applies the softcap exactly and skips masked blocks; eager builds T x T
        self.attention("flex_attention")

    def attention(self, name: str) -> None:
        original = self.model.config._attn_implementation
        self.model.set_attn_implementation(name)
        self.restores.append(lambda: self.model.set_attn_implementation(original))

    def c12(self) -> None:
        import torch

        _, fused_cls, part_cls = modules()
        groups = 0
        for module in list(self.model.modules()):
            for names in GROUPS:
                linears: list[Any] = [getattr(module, name, None) for name in names]
                if not all(isinstance(lin, torch.nn.Linear) for lin in linears):
                    continue
                if len({lin.bias is None for lin in linears}) != 1:
                    continue
                fused = fused_cls(linears)
                self.patch(module, "fused_" + names[0], fused)
                for i, name in enumerate(names):
                    self.patch(module, name, part_cls(fused, i))
                groups += 1
        if not groups:
            raise Skip("projections are already fused")

    def c8(self) -> None:
        import torch

        if self.strict:
            cache_relative_projections(self.model, self.patch)
            return
        memo_cls, _, _ = modules()
        encoders = [m for m in self.model.modules() if hasattr(m, "get_rel_embedding")]
        if not encoders:
            raise Skip("no relative position embeddings")
        cache_positions()
        with torch.no_grad():
            for encoder in encoders:
                rel = encoder.get_rel_embedding()
                if rel is None:
                    raise Skip("relative attention is disabled")
                encoder.get_rel_embedding = lambda rel=rel: rel
                for module in list(encoder.modules()):
                    for name in RELATIVE:
                        if isinstance(getattr(module, name, None), torch.nn.Module):
                            setattr(module, name, memo_cls(getattr(module, name), rel))

    def u6(self) -> None:
        encoders = [m for m in self.model.modules() if type(m).__name__ == "DebertaV2Encoder"]
        steps = [getattr(m, "z_steps", 0) for m in self.model.modules()]
        if len(encoders) != 1 or encoders[0].conv is not None or any(s > 1 for s in steps):
            raise Skip("needs one DeBERTa-v2 encoder without a convolution layer")
        pack_cls, layer_cls = packed_modules()
        self.pack = pack = pack_cls()
        layers = encoders[0].layer
        for i, layer in enumerate(list(layers)):
            self.patch(layers, str(i), layer_cls(layer, pack, i == 0, i == len(layers) - 1))
        inner = self.inner

        def packed(x: dict[str, Any]) -> Any:
            x = dict(x)
            idx = x.pop("pack", None)
            pack.take, pack.put = (None, None) if idx is None else (idx[0], idx[1])
            pack.shape = tuple(x["input_ids"].shape)
            return inner(x)

        self.inner = packed

    def u4(self) -> None:
        import torch
        from torch._dynamo.backends.registry import lookup_backend

        inner = self.inner
        if not self.strict:
            self.inner = torch.compile(
                lambda x: inner(x), dynamic=False if "u1" in self.rules else None
            )
            return
        if self.strict and torch._dynamo.config.suppress_errors:
            raise ValueError("Compile fallback must be disabled")
        backend = lookup_backend("inductor")

        def counted(graph: Any, inputs: Any) -> Any:
            self.compile_count += 1
            return backend(graph, inputs)

        self.inner = torch.compile(
            lambda x: inner(x),
            backend=counted,
            dynamic=True,
            fullgraph=True,
        )

    def u1(self) -> None:
        import torch

        if not torch.cuda.is_available():
            raise Skip("CUDA is unavailable")
        if not self.strict:
            cache_positions()
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()

    def replay(self, inputs: dict[str, Any]) -> Any:
        import torch

        assert self.graphs is not None
        length = inputs["input_ids"].shape[1]
        bucket = length if self.strict else next(b for b in BUCKETS if b >= length)
        if bucket not in self.graphs:
            static = {
                key: torch.zeros(1, bucket, dtype=value.dtype, device=value.device)
                for key, value in inputs.items()
            }
            static["input_ids"].fill_(self.pad)
            for key, value in inputs.items():
                static[key][:, :length].copy_(value)
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(3):
                    self.inner(static)
            torch.cuda.current_stream().wait_stream(self.stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                out = self.inner(static)
            self.graphs[bucket] = static, graph, out
        static, graph, out = self.graphs[bucket]
        for key, value in inputs.items():
            static[key].fill_(self.pad if key == "input_ids" else 0)
            static[key][:, :length] = value
        graph.replay()
        return out.clone()


def causal_attention(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any,
    dropout: float = 0.0,
    scaling: Any = None,
    **kwargs: Any,
) -> Any:
    """Mask-free causal SDPA for one unpadded sequence; anything else keeps the native path."""
    import torch.nn.functional as F
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    rows, q, k = query.shape[0], query.shape[2], key.shape[2]
    if (
        rows != 1
        or not getattr(module, "is_causal", False)
        or q not in (1, k)
        or dropout
        or kwargs.get("sliding_window")
        or kwargs.get("softcap")
    ):
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
        )
    # branches, not expressions: under dynamic shapes a comparison is a SymBool, which SDPA rejects
    causal = True if q > 1 else False
    gqa = True if key.shape[1] != query.shape[1] else False
    out = F.scaled_dot_product_attention(
        query, key, value, is_causal=causal, scale=scaling, enable_gqa=gqa
    )
    return out.transpose(1, 2).contiguous(), None


def pack_indices(attention_mask: Any) -> Any:
    """Real-token rows for u6, padded to a multiple of 64 so compiled shapes repeat."""
    import torch

    flat = attention_mask.reshape(-1).nonzero().squeeze(1)
    total = attention_mask.numel()
    extra = min(total, -(-flat.numel() // 64) * 64) - flat.numel()
    # spare rows read row 0 and are written to the extra row `total`, which unpack drops
    take = torch.cat([flat, flat.new_zeros(extra)])
    put = torch.cat([flat, flat.new_full((extra,), total)])
    return torch.stack([take, put])


def compare_outputs(
    reference: list[dict[str, Any]], candidate: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare supplied outputs; run/serve never invoke an implicit reference pass."""
    valid = bool(reference) and len(reference) == len(candidate)
    for a, b in zip(reference, candidate):
        valid = valid and "label" in a and "label" in b
        x, y = a.get("logits"), b.get("logits")
        valid = valid and isinstance(x, list) and isinstance(y, list)
        if not isinstance(x, list) or not isinstance(y, list):
            continue
        valid = valid and bool(x) and len(x) == len(y)
        valid = valid and all(type(v) in (int, float) and math.isfinite(v) for v in x + y)
    if not valid:
        return {
            "passed": False,
            "reason": "invalid_outputs",
            "label_changes": None,
            "max_abs_logit_error": None,
        }
    changes = sum(a["label"] != b["label"] for a, b in zip(reference, candidate))
    error = max(
        (
            abs(x - y)
            for a, b in zip(reference, candidate)
            for x, y in zip(a["logits"], b["logits"])
        ),
        default=0.0,
    )
    return {"passed": changes == 0, "label_changes": changes, "max_abs_logit_error": error}


def cache_relative_projections(model: Any, patch: Any = setattr) -> None:
    """Cache only the explicit relative-attention call, not input-dependent projections."""
    import torch

    class RelativeProjection(torch.nn.Module):
        def __init__(self, linear: Any, relative: Any, sliced: bool) -> None:
            super().__init__()
            self.linear = linear
            self.relative_call = False
            self.sliced = sliced
            self.register_buffer("projected", linear(relative).detach().clone(), persistent=False)

        def forward(self, inputs: Any) -> Any:
            if self.relative_call:
                if self.sliced:
                    span = inputs.shape[-2]
                    full = self.projected.shape[-2]
                    if span > full or span % 2:
                        raise ValueError("Relative projection span changed")
                    return self.projected[:, (full - span) // 2 : (full + span) // 2].clone()
                if inputs.shape != self.projected_input_shape:
                    raise ValueError("Relative projection input shape changed")
                return self.projected.clone()
            return self.linear(inputs)

    found = 0
    with torch.no_grad():
        for encoder in [m for m in model.modules() if hasattr(m, "get_rel_embedding")]:
            rel = encoder.get_rel_embedding()
            if rel is None:
                continue
            for attention in list(encoder.modules()):
                method = (
                    "disentangled_attention_bias"
                    if hasattr(attention, "disentangled_attention_bias")
                    else "disentangled_att_bias"
                )
                if not hasattr(attention, method):
                    continue
                if attention.training:
                    raise ValueError("c8 requires eval relative attention")
                sliced = method == "disentangled_att_bias"
                extent = attention.max_relative_positions if sliced else attention.pos_ebd_size
                relative = rel[: extent * 2].unsqueeze(0)
                names = (
                    tuple(n for n in ("pos_proj", "pos_q_proj") if hasattr(attention, n))
                    if sliced
                    else ("query_proj", "key_proj")
                    if attention.share_att_key
                    else tuple(
                        name
                        for name in ("pos_query_proj", "pos_key_proj")
                        if hasattr(attention, name)
                    )
                )
                projections = []
                for name in names:
                    projection = RelativeProjection(getattr(attention, name), relative, sliced)
                    projection.projected_input_shape = relative.shape
                    patch(attention, name, projection)
                    projections.append(projection)
                original = getattr(attention, method)
                if sliced:
                    original = shape_based_relative_bias(original)

                def bias(
                    *args: Any,
                    original: Any = original,
                    projections: Any = projections,
                    **kwargs: Any,
                ) -> Any:
                    for projection in projections:
                        projection.relative_call = True
                    try:
                        return original(*args, **kwargs)
                    finally:
                        for projection in projections:
                            projection.relative_call = False

                patch(attention, method, bias)
                found += len(projections)
    if not found:
        raise ValueError("c8 found no supported relative projections")


def shape_based_relative_bias(method: Any) -> Any:
    """Keep native DeBERTa v1 arithmetic, with a symbolic shape-only attention span."""
    function = method.__func__
    if "compute_attention_span" not in function.__code__.co_names:
        raise ValueError("Unsupported DeBERTa relative attention span implementation")

    def span(query_layer: Any, key_layer: Any, max_relative_positions: int) -> Any:
        return min(max(query_layer.size(-2), key_layer.size(-2)), max_relative_positions)

    # A private globals mapping keeps other models and the Transformers module unchanged.
    adapted = FunctionType(
        function.__code__,
        {**function.__globals__, "compute_attention_span": span},
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    adapted.__kwdefaults__ = function.__kwdefaults__
    return MethodType(adapted, method.__self__)


def cache_positions() -> None:
    from transformers.models.deberta import modeling_deberta as v1
    from transformers.models.deberta_v2 import modeling_deberta_v2 as v2

    for module in (v1, v2):
        build = getattr(module, "build_relative_position", None)
        if build is None or getattr(build, "memo", False):
            continue

        def cached(*args: Any, build: Any = build, memo: dict = {}, **kwargs: Any) -> Any:
            key = tuple(getattr(a, "shape", a) for a in args) + tuple(kwargs.items())
            key += tuple(a.device for a in args if hasattr(a, "device"))
            if key not in memo:
                memo[key] = build(*args, **kwargs)
            return memo[key]

        cached.memo = True  # type: ignore[attr-defined]
        module.build_relative_position = cached


@functools.cache
def modules() -> tuple[Any, Any, Any]:
    import torch
    import torch.nn.functional as F

    class Memo(torch.nn.Module):
        def __init__(self, linear: Any, rel: Any) -> None:
            super().__init__()
            self.linear = linear
            self.ptr = rel.untyped_storage().data_ptr()
            self.cache: dict[Any, Any] = {}

        def forward(self, x: Any) -> Any:
            if x.untyped_storage().data_ptr() != self.ptr:
                return self.linear(x)
            key = (x.data_ptr(), x.shape)
            if key not in self.cache:
                self.cache[key] = self.linear(x)
            return self.cache[key].clone()

    class Fused(torch.nn.Module):
        def __init__(self, linears: list[Any]) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.cat([lin.weight for lin in linears]).detach())
            bias = None if linears[0].bias is None else torch.cat([lin.bias for lin in linears])
            self.bias = None if bias is None else torch.nn.Parameter(bias.detach())
            self.sizes = [lin.out_features for lin in linears]
            self.x: Any = None
            self.out: Any = None

    class Part(torch.nn.Module):
        def __init__(self, fused: Any, i: int) -> None:
            super().__init__()
            self.f = [fused]
            self.i = i
            start = sum(fused.sizes[:i])
            self.span = slice(start, start + fused.sizes[i])

        def forward(self, x: Any) -> Any:
            f = self.f[0]
            if x is not f.x:
                if self.i:
                    bias = None if f.bias is None else f.bias[self.span]
                    return F.linear(x, f.weight[self.span], bias)
                f.x, f.out = x, F.linear(x, f.weight, f.bias).split(f.sizes, -1)
            out = f.out[self.i]
            if self.i == len(f.sizes) - 1:
                f.x, f.out = None, None
            return out

    return Memo, Fused, Part


@functools.cache
def packed_modules() -> tuple[Any, Any]:
    import torch

    class Pack:
        """u6: where real tokens are read from and written to, and the padded batch shape."""

        def __init__(self) -> None:
            self.take: Any = None
            self.put: Any = None
            self.shape: Any = None

    class PackedLayer(torch.nn.Module):
        """DeBERTa-v2 layer on real tokens only; attention still sees the padded layout.

        Padded rows are zero there and the attention mask already excludes them. The state
        stays packed between layers: the first layer packs, the last unpacks.
        """

        def __init__(self, layer: Any, pack: Any, first: bool, last: bool) -> None:
            super().__init__()
            self.layer = layer
            self.pack = pack
            self.first = first
            self.last = last

        def unpack(self, h: Any) -> Any:
            rows, length = self.pack.shape
            out = h.new_zeros(rows * length + 1, h.shape[-1]).index_copy(0, self.pack.put, h)
            return out[:-1].view(rows, length, -1)

        def forward(
            self,
            hidden_states: Any,
            attention_mask: Any,
            query_states: Any = None,
            relative_pos: Any = None,
            rel_embeddings: Any = None,
            output_attentions: bool = False,
        ) -> Any:
            if self.pack.take is None or query_states is not None or output_attentions:
                return self.layer(
                    hidden_states,
                    attention_mask,
                    query_states=query_states,
                    relative_pos=relative_pos,
                    rel_embeddings=rel_embeddings,
                    output_attentions=output_attentions,
                )
            take = self.pack.take
            if self.first:
                padded = hidden_states
                h = hidden_states.reshape(-1, hidden_states.shape[-1]).index_select(0, take)
            else:
                h, padded = hidden_states, self.unpack(hidden_states)
            attention = self.layer.attention
            context, _ = attention.self(
                padded,
                attention_mask,
                False,
                relative_pos=relative_pos,
                rel_embeddings=rel_embeddings,
            )
            context = context.reshape(-1, context.shape[-1]).index_select(0, take)
            hidden = attention.output(context, h)
            out = self.layer.output(self.layer.intermediate(hidden), hidden)
            return (self.unpack(out) if self.last else out), None

    return Pack, PackedLayer

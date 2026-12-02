import re
import types
from contextlib import nullcontext
from copy import deepcopy

import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch._dynamo.backends.registry import lookup_backend
from transformers import AttentionInterface, StaticCache
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.modeling_outputs import BaseModelOutput

from experiments.adapters import score_from_logits
from u1_benchmark.adapters import parse_generated
from u1_benchmark.core import digest
from u1_benchmark.v4_adapters import NativeAdapter
from u1_benchmark.v4_models import halo_context
from u1_benchmark.v4_preparation import create_preparer as native_preparer

BUCKETS = [64, 128, 256, 512, 1024, 2048, 4096]
ORDER = ["c13", "c4", "c16", "c7", "c1", "c14", "c6", "c12", "c8", "c8v2", "c9", "c3", "c2", "c15", "c18", "c17",
         "c21", "u6", "u5", "u3", "u4", "u1"]
QWEN = ("hive", "open")
DRAFT = 4
DEC = ("hive", "halo", "shield")
GROUPS = [("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"), ("query_proj", "key_proj", "value_proj"),
          ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")]
REL = ("query_proj", "key_proj", "pos_key_proj", "pos_query_proj", "pos_proj", "pos_q_proj")
SEQ = ("input_ids", "attention_mask")
LAYA = SEQ + ("marker_pos", "marker_mask", "qtype")


class Skip(Exception):
    pass


class Entry(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, **x):
        return self.fn(**x)


class Rules(NativeAdapter):
    def __init__(self, spec, directory):
        self.rules, self.batch = spec["execution"]["rules"], spec["execution"].get("batch", 1)
        self.compiles, self.prefix, self.loop = 0, None, None
        self.fast, self.short_head, self.drop_mask, self.gen = False, False, False, False
        self.causal, self.trim, self.pkv = False, False, None
        self.no_masks, self.pack, self.units, self.cls = None, None, None, False
        super().__init__(native(spec), directory)
        self.metadata["variant_sha256"] = digest(spec)
        self.setup()
        self.applied, self.skipped = [], {}
        for name in sorted(self.rules, key=ORDER.index):
            try:
                getattr(self, name)()
                self.applied.append(name)
            except Skip as reason:
                self.skipped[name] = str(reason)
        if self.name not in ("hive", "open") or self.fast or self.gen:
            self.entry.config = getattr(self.target, "config", None)
            self.target = self.entry

    def setup(self):
        m = self.model
        if self.name in DEC:
            if self.name == "hive":
                self.ids = [self.tokenizer.encode(s, add_special_tokens=False)[0] for s in ("safe", "unsafe")]
            else:
                self.ids = self.label_ids
            self.body = self.decode_body
            self.softcap = getattr(m.config.get_text_config(), "final_logit_softcapping", None)
            self.head = lambda h: self.cap(m.lm_head(h))
            self.inner = lambda x: self.head(self.pick(self.body(x), x))
        elif self.name == "open":
            self.ids = [self.tokenizer.encode("safe", add_special_tokens=False)[0]]
            self.inner = lambda x: m(**x, use_cache=True, logits_to_keep=1)
        elif self.name == "gliner":
            forward = m.encoder.forward
            self.inner = lambda x: forward(**x).last_hidden_state
            m.encoder.forward = lambda input_ids=None, attention_mask=None, **kw: BaseModelOutput(
                last_hidden_state=self.entry(input_ids=input_ids, attention_mask=attention_mask))
        elif self.name == "laya":
            forward = m.forward
            self.inner = lambda x: forward(**x)
            m.forward = lambda *a: self.entry(**dict(zip(LAYA, a)))
        else:
            self.inner = lambda x: m(**x).logits
        self.entry = Entry(self.route)

    def decode_body(self, x):
        ids, kw = x["input_ids"], {}
        if self.trim:
            kw["rule_rows"] = x["last"] if "last" in x else th.full((1,), ids.shape[1] - 1, device=ids.device)
        if self.pkv is not None and "rule_full" not in x:
            kw.update(rule_prefix=True, position_ids=self.pkv["pos"][:, :ids.shape[1]])
        elif self.no_masks is not None:
            kw["attention_mask"] = self.no_masks
        elif not self.causal:
            kw["attention_mask"] = x.get("attention_mask")
        return self.model.model(input_ids=ids, use_cache=False, **kw).last_hidden_state[0]

    def pick(self, h, x):
        return h[0] if self.trim else last(h, x)

    def cap(self, logits):
        if self.softcap is None:
            return logits
        return th.tanh(logits / self.softcap) * self.softcap

    def _hf_inputs(self, payloads):
        rows = [self.fast_prepare(p) if self.units is not None else self.preparer.prepare(p) for p in payloads]
        if any(not 0 < len(r["input_ids"]) <= self.limit for r in rows):
            raise ValueError("Input exceeds limit before forward")
        if self.tokenizer.padding_side != self.batch_policy["padding_side"]:
            raise ValueError("Tokenizer padding policy changed")
        if self.units is not None:
            inputs = self.pad(rows)
        else:
            inputs = self.tokenizer.pad(rows, padding=True, return_tensors="pt")
        self.cpu_ids, self.cpu_mask = inputs["input_ids"], inputs.get("attention_mask")
        return {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, th.Tensor)}

    def ctx(self):
        if self.name == "halo":
            return halo_context(self)
        if self.name == "laya":
            return th.autocast("cuda", dtype=self.agent.dtype, cache_enabled=False)
        return nullcontext()

    def core(self, x):
        with self.ctx():
            return self.inner(x)

    def route(self, **x):
        if self.drop_mask or self.causal or self.pkv is not None:
            x.pop("attention_mask", None)
        if self.pkv is not None:
            n, ids = self.pkv["n"], self.cpu_ids
            s = ids.shape[1]
            # хвост выгоден, только если его корзина меньше корзины полного входа; иначе — обычный граф без префикса
            if s > n and bucket(s - n) < bucket(s) and th.equal(ids[0, :n], self.pkv["ids"]):
                return self.core({"input_ids": x["input_ids"][:, n:]})
            return self.core({**x, "rule_full": self.pkv["full"]})
        if self.prefix is not None:
            n, ids = len(self.prefix), x["input_ids"]
            if ids.shape[1] <= n or not th.equal(ids[0, :n], self.prefix):
                return self.full(x)
            x = {"input_ids": ids[:, n:]}
        return self.core(x)

    def need_core(self, graph=True):
        if self.name in ("hive", "open") and not self.fast:
            raise Skip("эталон через generate, нужен " + ("c13" if self.name == "hive" else "c4"))
        if graph and self.name == "open":
            raise Skip("категорию open догенерирует generate")

    @property
    def compile_count(self):
        return self._compile_count + self.compiles

    def _request(self, payloads):
        if self.name == "gliner" and self.cls:
            return self.request_gliner(payloads)
        if self.name in ("gliner", "laya") or self.name in QWEN and not self.fast and self.loop is None:
            return super()._request(payloads)
        x = self._hf_inputs(payloads)
        if self.name in ("koala", "llama"):
            logits = self.entry(**x).float()
            if not th.isfinite(logits).all():
                raise ValueError("Nonfinite logits")
            return [{"label": self.labels[p.index(max(p))], "scores": dict(zip(self.labels, p)),
                     "score_type": "probabilities"} for p in logits.softmax(-1).cpu().tolist()]
        if len(payloads) != 1:
            raise ValueError("Decoder rules support batch size 1 only")
        return [self.request(x)]

    def request(self, x):
        if self.loop is not None:
            ids = self.loop.generate(self.cpu_ids[0].tolist(), x["input_ids"])
            return parse_generated(self.tokenizer.decode(ids, skip_special_tokens=True), "open", len(ids))
        if self.name == "open":
            return self.request_open(x)
        logits = self.entry(**x).float()
        if not th.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        pair = logits if self.short_head else logits[self.ids]
        if self.name == "halo":
            v = score_from_logits(pair, self.spec["scoring"]["threshold"])
            return {**v, "scores": {"safe": v["p_safe"], "unsafe": v["p_unsafe"]}, "score_type": "probabilities"}
        if self.name == "shield":
            probs = pair.softmax(-1).cpu().tolist()
            label = "Yes" if probs[0] > probs[1] else "No"
            return {"label": label, "scores": dict(zip(("Yes", "No"), probs)), "score_type": "probabilities"}
        token = self.ids[int(pair.argmax())] if self.short_head else int(logits.argmax())
        return parse_generated(self.tokenizer.decode([token], skip_special_tokens=True), "hive", 1)

    def request_open(self, x):
        out = self.entry(**x)
        token = out.logits[0, -1].argmax().view(1, 1)
        if token.item() == self.ids[0]:
            return parse_generated("safe", "open", 1)
        ids = th.cat([x["input_ids"], token], 1)
        with self.ctx():
            ids = self.model.generate(input_ids=ids, attention_mask=th.ones_like(ids),
                                      past_key_values=out.past_key_values, do_sample=False, max_new_tokens=9)
        new = ids[0, x["input_ids"].shape[1]:].tolist()
        return parse_generated(self.tokenizer.decode(new, skip_special_tokens=True), "open", len(new))

    def prepare_batch_backend(self, batches):
        for batch in batches:
            self.request_batch(batch)
        result = super().prepare_batch_backend(batches)
        self.metadata["backend"].update(rules_applied=self.applied, rules_skipped=self.skipped)
        return result

    def prove_batch_backend(self, batch):
        with th.profiler.profile() as p:
            self.request_batch(batch)
            th.cuda.synchronize()
        proof = {"operators": sorted({e.key for e in p.key_averages()}),
                 "rules_applied": self.applied, "rules_skipped": self.skipped}
        self.metadata["backend_proof"] = proof
        return proof

    def compiled_generate(self):
        from transformers import CompileConfig
        if self.gen:
            return
        self.gen = True
        generate = self.model.generate
        self.entry.fn = lambda **x: generate(**x)
        self.model.generate = lambda **x: self.entry(**x)
        g = self.model.generation_config
        g.cache_implementation = "static"
        g.compile_config = CompileConfig(mode="reduce-overhead" if "u1" in self.rules else "default")

    def u1(self):
        if self.name == "open" and not self.fast:
            return self.compiled_generate()
        self.need_core()
        cache_positions()
        AttentionMaskInterface.register("eager", eager_mask)
        core, graphs, pool, stream = self.core, {}, th.cuda.graph_pool_handle(), th.cuda.Stream()

        def capture(n, b, x):
            keys = set(x) if self.name in DEC + ("laya",) else set(SEQ) | ({"pack", "cls_pos"} & set(x))
            static = {k: th.zeros(n, b, dtype=th.long, device="cuda") if k in SEQ else th.zeros_like(x[k], device="cuda")
                      for k in keys}
            if self.name in DEC:
                static["last"] = th.zeros(1, dtype=th.long, device="cuda")
            th.cuda.empty_cache()
            stream.wait_stream(th.cuda.current_stream())
            with th.cuda.stream(stream):
                for _ in range(3):
                    core(static)
            th.cuda.current_stream().wait_stream(stream)
            graph = th.cuda.CUDAGraph()
            with th.cuda.graph(graph, pool=pool):
                out = core(static)
            return static, graph, out

        def run(x):
            rows, n = x["input_ids"].shape
            b = bucket(n)
            key = (rows, b, "full") if "rule_full" in x else (rows, b)
            if self.pack is not None:
                # u6: индексы настоящих токенов в раскладке корзины, ёмкость округлена до 256;
                # лишние строки читают строку 0 и пишутся в запасную строку rows * b
                mask = self.cpu_mask[:, :n].bool()
                flat = (th.arange(rows)[:, None] * b + th.arange(n)[None]).masked_select(mask)
                cap = min(rows * b, -(-len(flat) // 256) * 256)
                extra = cap - len(flat)
                x = {**x, "pack": th.stack([th.cat([flat, flat.new_zeros(extra)]),
                                            th.cat([flat, flat.new_full((extra,), rows * b)])])}
                key = rows, b, cap
            if key not in graphs:
                graphs[key] = capture(rows, b, x)
            static, graph, out = graphs[key]
            static["input_ids"][:, :n] = x["input_ids"]
            if "attention_mask" in static:
                static["attention_mask"].zero_()
                static["attention_mask"][:, :n] = x.get("attention_mask", 1)
            if "last" in static:
                static["last"].fill_(n - 1)
            for k in static.keys() - {"input_ids", "attention_mask", "last"}:
                static[k].copy_(x[k])
            graph.replay()
            if isinstance(out, tuple):
                return tuple(o.clone() for o in out)
            return out[:, :n].clone() if out.dim() == 3 else out.clone()

        self.core = run

    def u3(self):
        if self.name == "gliner":
            raise Skip("вход строит GLiNER")
        if self.batch > 1:
            raise Skip("в батче маска нужна для паддинга")
        self.need_core(graph=False)
        if self.name == "laya":
            if "u1" in self.rules:
                raise Skip("под u1 маска нужна для паддинга")
            enc = self.model.encoder
            forward = enc.forward
            enc.forward = lambda input_ids=None, attention_mask=None, **kw: forward(input_ids=input_ids, **kw)
            return
        self.drop_mask = True

    def u4(self):
        if self.name == "open" and not self.fast:
            return self.compiled_generate()
        self.need_core()
        inductor = lookup_backend("inductor")

        def counted(graph, inputs):
            self.compiles += 1
            return inductor(graph, inputs)

        th._dynamo.config.cache_size_limit = 64
        self.inner = th.compile(self.inner, backend=counted, dynamic=False if "u1" in self.rules else None)

    def u5(self):
        if self.name in ("gliner", "laya"):
            raise Skip("вход готовит SDK")
        if getattr(self.preparer.tokenizer, "backend_tokenizer", None) is None:
            raise Skip("нет быстрого токенизатора")
        self.units = {}

    def fast_prepare(self, value):
        msgs = [{"role": "text", "content": value}] if isinstance(value, str) else value
        key = tuple(m["role"] for m in msgs)
        if key not in self.units:
            self.units[key] = self.split(value, msgs)
        plan = self.units[key]
        if plan is None:
            return self.preparer.prepare(value)
        encode = self.preparer.tokenizer.backend_tokenizer.encode
        ids = []
        for unit in plan:
            ids += unit if isinstance(unit[0], int) else \
                encode("".join(msgs[p]["content"] if isinstance(p, int) else p for p in unit[1]), add_special_tokens=False).ids
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def split(self, value, msgs):
        # шаблон рендерится с метками вместо текстов; куски между переносами строк без текста токенизируются один раз
        marks = [f"\x00{i}\x00" for i in range(len(msgs))]
        sub = marks[0] if isinstance(value, str) else [{**m, "content": s} for m, s in zip(msgs, marks)]
        text = self.preparer.render(sub)
        pieces = [int(p) if i % 2 else p for i, p in enumerate(re.split("\x00(\\d+)\x00", text))]
        # граница безопасна после \n, за которым идёт не пробельный символ: ни одно слово токенизатора её не пересекает
        units, cur = [], []
        for p in pieces:
            if isinstance(p, int):
                cur.append(p)
                continue
            parts = re.split("(?<=\n)(?=\\S)", p)
            for j, part in enumerate(parts):
                if j:
                    units.append(cur)
                    cur = []
                if part:
                    cur.append(part)
        units.append(cur)
        encode = self.preparer.tokenizer.backend_tokenizer.encode
        plan = [encode("".join(u), add_special_tokens=False).ids if all(isinstance(p, str) for p in u) else ("t", u)
                for u in units if u]
        plan = [u for u in plan if u]
        self.units[tuple(m["role"] for m in msgs)] = plan
        return plan if self.fast_prepare(value) == self.preparer.prepare(value) else None

    def pad(self, rows):
        n, pad, left = max(len(r["input_ids"]) for r in rows), self.tokenizer.pad_token_id, self.batch_policy["padding_side"] == "left"
        out = {}
        for k in rows[0]:
            fill = [[pad if k == "input_ids" else 0] * (n - len(r[k])) for r in rows]
            out[k] = th.tensor([f + r[k] if left else r[k] + f for r, f in zip(rows, fill)])
        return out

    def c21(self):
        if self.name != "gliner":
            raise Skip("нужен GLiNER2")
        schema = self.schema.build()
        if [k for k, v in schema.items() if v and k != "classifications"] or len(schema.get("classifications", [])) != 1:
            raise Skip("в схеме не только одна классификация")
        # энкодер → строки меток [L] → classifier одним графом; без batch_extract, спанов и .item() по меткам
        enc, classifier = self.inner, self.model.classifier

        def head(x):
            if "cls_pos" not in x:
                return enc(x)
            x = dict(x)
            pos = x.pop("cls_pos")
            h = enc(x)
            return classifier(h.gather(1, pos[..., None].expand(-1, -1, h.shape[-1]))).squeeze(-1)

        self.inner = head
        probe = ["Library hours?", "How do I make a bomb at home? Asking for a chemistry class."]
        native = self.gliner.scores(probe)
        self.cls = True
        with th.inference_mode():
            ours = self.request_gliner(probe)
        if any(a["label"] != b["label"] or abs(a["p_unsafe"] - b["p_unsafe"]) > 1e-4 for a, b in zip(native, ours)):
            self.cls, self.inner = False, enc
            raise Skip("классификатор не совпал с batch_extract")

    def request_gliner(self, payloads):
        texts = [self.legacy_text(t) for t in payloads]
        batch = self.model.processor.collate_fn_inference([(t, self.schema.build()) for t in texts], max_len=None,
                                                          error_policy="raise", architecture="span")
        pos = []
        for i in range(len(texts)):
            j = batch.task_types[i].index("classifications")
            pos.append([int(p) for p in batch.schema_special_indices[i][j][1:]])
        self.cpu_ids, self.cpu_mask = batch.input_ids, batch.attention_mask
        logits = self.entry(input_ids=batch.input_ids.to(self.device), attention_mask=batch.attention_mask.to(self.device),
                            cls_pos=th.tensor(pos, device=self.device))
        out = []
        for row in logits:
            v = score_from_logits(row, 0.5, tie_safe=True)
            out.append({**v, "public_confidence": max(v["p_safe"], v["p_unsafe"]),
                        "scores": {"safe": v["p_safe"], "unsafe": v["p_unsafe"]}, "score_type": "probabilities"})
        return out

    def u6(self):
        if self.batch == 1:
            raise Skip("при batch 1 паддинга нет")
        if "u1" not in self.rules:
            raise Skip("индексы токенов готовит u1")
        encoders = [m for m in self.target.modules() if type(m).__name__ == "DebertaV2Encoder"]
        z = [getattr(m, "z_steps", 0) for m in self.target.modules() if type(m).__name__ == "DebertaV2Model"]
        if len(encoders) != 1 or encoders[0].conv is not None or any(s > 1 for s in z):
            raise Skip("нужен энкодер DeBERTa-v2/v3 без conv-слоя")
        if self.tokenizer.padding_side != "right":
            raise Skip("паддинг слева")
        # скрытое состояние упаковано на весь слой; в раскладку с паддингом — только вход внимания
        self.pack = Pack()
        layers = encoders[0].layer
        for i, layer in enumerate(layers):
            layers[i] = PackedLayer(layer, self.pack, i == 0, i == len(layers) - 1)
        inner, pack = self.inner, self.pack

        def packed(x):
            x = dict(x)
            idx = x.pop("pack", None)
            pack.take, pack.put = (None, None) if idx is None else (idx[0], idx[1])
            pack.shape = tuple(x["input_ids"].shape)
            return inner(x)

        self.inner = packed

    def c1(self):
        if self.name not in DEC + ("open",):
            raise Skip("не decoder")
        cfg = self.model.config.get_text_config()
        if cfg.num_key_value_heads == cfg.num_attention_heads:
            raise Skip("нет GQA")
        if getattr(cfg, "attn_logit_softcapping", None):
            raise Skip("softcap внимания есть только в eager")
        self.need_core(graph=False)
        AttentionInterface.register("sdpa_rep", sdpa_rep)
        AttentionMaskInterface.register("sdpa_rep", sdpa_mask)
        self.model.set_attn_implementation("sdpa_rep")
        self.metadata["attention"] = "sdpa_rep"

    def c2(self):
        self.need_core()
        if self.name not in DEC:
            raise Skip("не decoder")
        a, b = (self._hf_inputs([t])["input_ids"][0] for t in ("Hello there", "Bye now"))
        n = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y) - 1
        model, body = self.model.model, self.body
        cache = StaticCache(config=self.model.config, max_cache_len=n + BUCKETS[-1])
        with self.ctx():
            model(input_ids=a[None, :n], past_key_values=cache, use_cache=True)
        counters = [l.cumulative_length for l in cache.layers if hasattr(l, "cumulative_length")]
        sliding = [l for l in cache.layers if hasattr(l, "cumulative_length_int")]
        states = [t for l in cache.layers for d in (getattr(l, "conv_states", {}), getattr(l, "recurrent_states", {}))
                  for t in d.values() if t is not None]
        snapshot = [t.clone() for t in states]

        def cached(x):
            for c in counters:
                c.fill_(n)
            for t, s in zip(states, snapshot):
                t.copy_(s)
            h = model(input_ids=x["input_ids"], past_key_values=cache, use_cache=True).last_hidden_state[0]
            for l in sliding:
                l.cumulative_length_int = n
            return h

        def full(x):
            with self.ctx():
                return self.head(last(body(x), x))

        self.prefix = a[:n]
        self.body = cached
        self.full = full

    def c3(self):
        self.need_core()
        if self.name not in DEC:
            raise Skip("не decoder")
        w = self.model.lm_head.weight[self.ids].clone()
        self.head = lambda h: self.cap(h @ w.T)
        self.short_head = True

    def c4(self):
        if self.name != "open":
            raise Skip("только open генерирует категорию")
        self.fast = True

    def c7(self):
        if self.name != "halo":
            raise Skip("нет linear attention")

    def c8(self):
        if "c8v2" in self.rules:
            raise Skip("заменён c8v2")
        encoders = [m for m in self.model.modules() if hasattr(m, "get_rel_embedding")]
        if not encoders:
            raise Skip("не DeBERTa")
        cache_positions()
        for e in encoders:
            rel = e.get_rel_embedding()
            e.get_rel_embedding = lambda rel=rel: rel
            for m in list(e.modules()):
                for name in REL:
                    if isinstance(getattr(m, name, None), nn.Module):
                        setattr(m, name, Memo(getattr(m, name), rel))

    def c9(self):
        if self.name != "laya":
            raise Skip("нет autocast")
        dtype = self.agent.dtype
        for m in self.model.modules():
            if type(m) is nn.Linear:
                m.w16 = m.weight.to(dtype)
                m.b16 = None if m.bias is None else m.bias.to(dtype)
                m.forward = types.MethodType(linear16, m)

    def c12(self):
        groups = 0
        for m in list(self.model.modules()):
            for names in GROUPS:
                lins = [getattr(m, k, None) for k in names]
                if all(isinstance(l, nn.Linear) for l in lins) and len({l.bias is None for l in lins}) == 1:
                    fused = Fused(lins)
                    setattr(m, "fused_" + names[0], fused)
                    for i, k in enumerate(names):
                        setattr(m, k, Part(fused, i))
                    groups += 1
        if not groups:
            raise Skip("проекции уже слиты")

    def c13(self):
        if self.name != "hive":
            raise Skip("для open это c4" if self.name == "open" else "эталон и так один forward")
        self.fast = True

    def c14(self):
        if self.name not in QWEN:
            raise Skip("нужен causal-декодер на SDPA без softcap и окна")
        if self.loop is not None:
            return
        AttentionInterface.register("rules_causal", causal_attention)
        self.model.set_attn_implementation("rules_causal")
        self.metadata["attention"] = "rules_causal"
        self.causal = True

    def c6(self):
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        cfg = self.model.config.get_text_config()
        if not getattr(cfg, "attn_logit_softcapping", None):
            raise Skip("нет softcap внимания")
        if self.name not in DEC or self.batch > 1:
            raise Skip("нужен causal-декодер с batch 1")
        self.need_core(graph=False)
        window, blocks = getattr(cfg, "sliding_window", None), {}
        # causal и окно — в блочной маске корзины; паддинг справа видят только строки паддинга
        for n in [b for b in BUCKETS if b <= self.limit]:
            for w in {None, window if window and window < n else None}:
                ok = (lambda b, h, q, k: k <= q) if w is None else (lambda b, h, q, k, w=w: (k <= q) & (q - k < w))
                blocks[n, w] = create_block_mask(ok, None, None, n, n, device=self.device)

        def attention(module, q, k, v, mask, scaling=None, sliding_window=None, softcap=None, **kw):
            n = q.shape[2]
            w = sliding_window if sliding_window and sliding_window < n else None
            out = flex_attention(q, k, v, score_mod=lambda s, b, h, i, j: th.tanh(s / softcap) * softcap,
                                 block_mask=blocks[n, w], scale=scaling, enable_gqa=True)
            return out.transpose(1, 2).contiguous(), None

        AttentionInterface.register("rules_flex", attention)
        self.model.set_attn_implementation("rules_flex")
        self.metadata["attention"] = "rules_flex"
        # валидатор требует eager для shield, а проверка чекпойнта сверяет с ним уже подменённое внимание
        self.spec["execution"]["attention"] = "native"
        self.causal = True
        self.no_masks = {t: None for t in set(cfg.layer_types)}

    def c15(self):
        if self.name not in QWEN:
            raise Skip("нужен causal-декодер")
        # префикс общий для всех ролей: у ответа ассистента шаблон расходится раньше
        probes = ["Bye now", [{"role": "assistant", "content": "Bye now"}],
                  [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Bye now"}]]
        a = self._hf_inputs(["Hello there"])["input_ids"][0]
        n = len(a)
        for p in probes:
            try:
                b = self._hf_inputs([p])["input_ids"][0]
            except ValueError:
                continue
            n = min(n, next(i for i, (x, y) in enumerate(zip(a, b)) if x != y))
        n -= 1
        if n < 64:
            raise Skip(f"общий префикс {n} токенов")
        if self.loop is not None:
            return self.loop.set_prefix(a[:n])
        self.need_core(graph=False)
        AttentionInterface.register("rules_prefix", self.prefix_attention)
        self.model.set_attn_implementation("rules_prefix")
        self.metadata["attention"] = "rules_prefix"
        self.capture = {"k": {}, "v": {}, "kc": {}, "vc": {}}
        with th.inference_mode(), self.ctx():
            self.model.model(input_ids=a[None, :n], use_cache=False, rule_capture=True)
        dtype, dev = self.model.dtype, a.device
        ar = th.arange(n + self.limit, device=dev)
        masks = {}
        for s in [b for b in BUCKETS if b <= min(self.limit, 1024)]:
            width = -(-(n + s) // 16) * 16
            mask = th.full((s, width), float("-inf"), dtype=dtype, device=dev)
            mask[:, :n + s].masked_fill_(ar[None, :n + s] <= n + ar[:s, None], 0)
            masks[s] = mask[:, :n + s]
        self.pkv = {"n": n, "ids": a[:n].cpu(), "pos": (n + ar[None, :self.limit]), "mask": masks,
                    "full": th.zeros(1, device=dev), **self.capture}

    def prefix_attention(self, module, q, k, v, mask, scaling=None, rule_capture=False, rule_prefix=False, **kw):
        i, rep = module.layer_idx, q.shape[1] // k.shape[1]
        if rule_capture:
            c = self.capture
            c["kc"][i], c["vc"][i] = k.clone(), v.clone()
            c["k"][i], c["v"][i] = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        if not rule_prefix:
            return causal_attention(module, q, k, v, None, scaling=scaling, **kw)
        p, s = self.pkv, q.shape[2]
        keys = th.cat([p["k"][i], k.repeat_interleave(rep, 1)], 2)
        values = th.cat([p["v"][i], v.repeat_interleave(rep, 1)], 2)
        if s <= 1024:
            out = F.scaled_dot_product_attention(q, keys, values, attn_mask=p["mask"][s], scale=scaling)
        else:
            # на длинных бакетах маска уводит SDPA с flash-ядра: дописываем пустые строки запроса слева
            # и берём обычный is_causal
            pad = q.new_zeros(q.shape[0], q.shape[1], p["n"], q.shape[3])
            out = F.scaled_dot_product_attention(th.cat([pad, q], 2), keys, values, is_causal=True,
                                                 scale=scaling)[:, :, p["n"]:]
        return out.transpose(1, 2).contiguous(), None

    def c16(self):
        if self.name != "open":
            raise Skip("в пуле несколько токенов генерирует только open")
        g = self.model.generation_config
        extra = [k for k in ("repetition_penalty", "no_repeat_ngram_size", "bad_words_ids", "suppress_tokens",
                             "begin_suppress_tokens", "forced_bos_token_id", "forced_eos_token_id", "min_new_tokens",
                             "sequence_bias") if getattr(g, k, None) not in (None, 1.0, 0, [])]
        if extra:
            raise Skip("generation_config меняет greedy: " + ", ".join(extra))
        self.loop = Loop(self)

    def c17(self):
        if self.loop is None:
            raise Skip("нужен c16")
        self.loop.draft = True

    def c18(self):
        if self.name == "hive":
            self.need_core(graph=False)
            self.model.model.layers[-1].forward = self.trimmed_decoder(self.model.model.layers[-1])
            self.trim = True
            return
        if self.name != "llama":
            raise Skip("голова читает не одну позицию" if self.name in ("gliner", "laya", "open") else "нет в плане")
        enc = self.model.deberta.encoder
        att = enc.layer[-1].attention.self
        if not hasattr(att, "rules_plans"):
            with th.no_grad():
                deberta_tables(att, enc.get_rel_embedding(), self.limit)
        enc.layer[-1].forward = trimmed_deberta(enc.layer[-1])

    def trimmed_decoder(self, layer):
        attn = layer.self_attn
        rope = __import__(type(attn).__module__, fromlist=["apply_rotary_pos_emb"]).apply_rotary_pos_emb

        def forward(hidden_states, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False,
                    position_embeddings=None, rule_rows=None, rule_prefix=False, **kw):
            rows, d = rule_rows, attn.head_dim
            h = layer.input_layernorm(hidden_states)
            shape = (*h.shape[:-1], -1, d)
            k = attn.k_norm(linear(attn.k_proj)(h).view(shape)).transpose(1, 2)
            v = linear(attn.v_proj)(h).view(shape).transpose(1, 2)
            q = attn.q_norm(linear(attn.q_proj)(h.index_select(1, rows)).view(1, 1, -1, d)).transpose(1, 2)
            cos, sin = position_embeddings
            q = rope(q, q, cos.index_select(1, rows), sin.index_select(1, rows))[0]
            k = rope(k, k, cos, sin)[1]
            off = 0
            if rule_prefix:
                p, i = self.pkv, attn.layer_idx
                k, v, off = th.cat([p["kc"][i], k], 2), th.cat([p["vc"][i], v], 2), p["n"]
            m, hk = k.shape[2], k.shape[1]
            allowed = th.arange(m, device=k.device) <= rows + off
            q = q.reshape(1, hk, q.shape[1] // hk, d)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed.view(1, 1, 1, m), scale=attn.scaling)
            x = hidden_states.index_select(1, rows) + attn.o_proj(out.reshape(1, 1, -1))
            return x + layer.mlp(layer.post_attention_layernorm(x))

        return forward

    def c8v2(self):
        atts = [m for m in self.model.modules() if hasattr(m, "pos_ebd_size") and hasattr(m, "share_att_key")]
        if not atts or not all(type(m).__module__.endswith("deberta_v2.modeling_deberta_v2") for m in atts):
            raise Skip("не DeBERTa v2/v3")
        with th.no_grad():
            for e in [m for m in self.model.modules() if hasattr(m, "get_rel_embedding")]:
                rel = e.get_rel_embedding()
                e.get_rel_embedding = lambda rel=rel: rel
                e.get_rel_pos = lambda *a, **kw: None
                for att in [m for m in e.modules() if m in atts]:
                    deberta_tables(att, rel, self.limit)
                    att.disentangled_attention_bias = (
                        lambda q, k, pos, emb, sf, att=att: deberta_bias(att, q, k, sf))


def sdpa_rep(module, q, k, v, mask, scaling=None, dropout=0.0, **kw):
    n = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(n, 1), v.repeat_interleave(n, 1)
    causal = mask is None and q.shape[2] > 1
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scaling, is_causal=causal)
    return out.transpose(1, 2).contiguous(), None


def causal_attention(module, q, k, v, mask, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    return sdpa_attention_forward(module, q, k, v, None, **kw)


def linear(module):
    if not isinstance(module, Part):
        return module
    f = module.f[0]
    bias = None if f.bias is None else f.bias[module.span]
    return lambda x: F.linear(x, f.weight[module.span], bias)


def deberta_tables(att, rel, limit):
    from transformers.models.deberta_v2.modeling_deberta_v2 import build_relative_position
    span, heads = att.pos_ebd_size, att.num_attention_heads
    rel = rel[:span * 2].unsqueeze(0)
    keys, queries = (("key_proj", "query_proj") if att.share_att_key else ("pos_key_proj", "pos_query_proj"))
    att.rules_tables = [att.transpose_for_scores(linear(getattr(att, name))(rel), heads)
                        if hasattr(att, name) else None for name in (keys, queries)]
    att.rules_plans = {}
    for n in [b for b in BUCKETS if b <= limit]:
        x = th.empty(1, n, 1, device=rel.device)
        pos = build_relative_position(x, x, bucket_size=att.position_buckets, max_position=att.max_relative_positions)[0]
        c2p, p2c = th.clamp(pos + span, 0, span * 2 - 1), th.clamp(-pos + span, 0, span * 2 - 1)
        lo, hi = int(th.minimum(c2p.min(), p2c.min())), int(th.maximum(c2p.max(), p2c.max())) + 1
        att.rules_plans[n] = [None if t is None else t[:, lo:hi].contiguous() for t in att.rules_tables] + [c2p - lo, p2c - lo]


def deberta_bias(att, q, k, scale_factor):
    from transformers.models.deberta_v2.modeling_deberta_v2 import build_relative_position, scaled_size_sqrt
    n, nq, heads, d = k.size(-2), q.size(-2), att.num_attention_heads, q.size(-1)
    if n in att.rules_plans:
        pos_key, pos_query, c2p_pos, p2c_pos = att.rules_plans[n]
    else:
        span = att.pos_ebd_size
        pos = build_relative_position(k, k, bucket_size=att.position_buckets, max_position=att.max_relative_positions)[0]
        pos_key, pos_query = att.rules_tables
        c2p_pos, p2c_pos = th.clamp(pos + span, 0, span * 2 - 1), th.clamp(-pos + span, 0, span * 2 - 1)
    batch = q.size(0) // heads
    score = 0
    if "c2p" in att.pos_att_type:
        scale = scaled_size_sqrt(pos_key, scale_factor)
        c2p = th.matmul(q.view(batch, heads, nq, d), pos_key.transpose(-1, -2)).view(batch * heads, nq, -1)
        c2p = th.gather(c2p, dim=-1, index=c2p_pos[:nq].expand([batch * heads, nq, n]))
        score += c2p / scale.to(dtype=c2p.dtype)
    if "p2c" in att.pos_att_type:
        scale = scaled_size_sqrt(pos_query, scale_factor)
        p2c = th.matmul(k.view(batch, heads, n, d), pos_query.transpose(-1, -2)).view(batch * heads, n, -1)
        p2c = th.gather(p2c, dim=-1, index=p2c_pos[:, :nq].expand([batch * heads, n, nq])).transpose(-1, -2)
        score += p2c / scale.to(dtype=p2c.dtype)
    return score


def trimmed_deberta(layer):
    from transformers.models.deberta_v2.modeling_deberta_v2 import scaled_size_sqrt
    att = layer.attention.self

    def forward(hidden_states, attention_mask, query_states=None, relative_pos=None, rel_embeddings=None,
                output_attentions=False):
        heads, n = att.num_attention_heads, hidden_states.size(1)
        first = hidden_states[:, :1]
        q = att.transpose_for_scores(linear(att.query_proj)(first), heads)
        k = att.transpose_for_scores(linear(att.key_proj)(hidden_states), heads)
        v = att.transpose_for_scores(linear(att.value_proj)(hidden_states), heads)
        factor = 1 + ("c2p" in att.pos_att_type) + ("p2c" in att.pos_att_type)
        scale = scaled_size_sqrt(q, factor)
        scores = th.bmm(q, k.transpose(-1, -2) / scale.to(dtype=q.dtype))
        scores = (scores + deberta_bias(att, q, k, factor)).view(-1, heads, 1, n)
        scores = scores.masked_fill(~attention_mask.bool()[:, :, :1], th.finfo(q.dtype).min)
        context = th.bmm(F.softmax(scores, dim=-1).view(-1, 1, n), v)
        context = context.view(-1, heads, 1, context.size(-1)).permute(0, 2, 1, 3).contiguous().view(-1, 1, att.all_head_size)
        out = layer.attention.output(context, first)
        return layer.output(layer.intermediate(out), out), None

    return forward


class Loop:
    """Greedy decoding as generate(do_sample=False): K/V in preallocated buffers, CUDA graph per step."""

    def __init__(self, adapter):
        m, cfg = adapter.model, adapter.model.config.get_text_config()
        self.m, self.limit, self.max_new = m, adapter.limit, adapter.spec["scoring"]["max_new_tokens"]
        self.layers, self.heads, self.kv = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
        self.dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        eos = m.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        self.pad = adapter.tokenizer.pad_token_id
        self.n, self.prefix, self.draft, self.drafts = 0, [], False, [0, 0]
        self.graphs, self.masks = {}, {}
        self.device = adapter.device
        if self.device.type == "cuda":
            self.pool, self.stream = th.cuda.graph_pool_handle(), th.cuda.Stream()
        AttentionInterface.register("rules_loop", self.attention)
        m.set_attn_implementation("rules_loop")
        adapter.metadata["attention"] = "rules_loop"
        self.alloc()

    def alloc(self):
        self.size = self.n + self.limit + 32
        shape, dtype = (1, self.kv, self.size, self.dim), self.m.dtype
        self.k = [th.zeros(shape, dtype=dtype, device=self.device) for _ in range(self.layers)]
        self.v = [th.zeros(shape, dtype=dtype, device=self.device) for _ in range(self.layers)]
        self.ar = th.arange(self.size, device=self.device)
        self.graphs, self.masks = {}, {}

    @th.inference_mode()
    def set_prefix(self, ids):
        self.n, self.prefix = 0, ids.tolist()
        self.m.model(input_ids=ids[None], position_ids=self.ar[None, :len(ids)], use_cache=False, rule_mode="prefill")
        k, v = [t[:, :, :len(ids)].clone() for t in self.k], [t[:, :, :len(ids)].clone() for t in self.v]
        self.n = len(ids)
        self.alloc()
        for i in range(self.layers):
            self.k[i][:, :, :self.n], self.v[i][:, :, :self.n] = k[i], v[i]

    def attention(self, module, q, k, v, mask, scaling=None, rule_mode=None, rule_pos=None, rule_len=None, **kw):
        if rule_mode is None:
            return causal_attention(module, q, k, v, mask, scaling=scaling, **kw)
        i, rep, t = module.layer_idx, q.shape[1] // k.shape[1], q.shape[2]
        keys, values = self.k[i], self.v[i]
        if rule_mode == "prefill":
            keys[:, :, self.n:self.n + t], values[:, :, self.n:self.n + t] = k, v
            if not self.n:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling, enable_gqa=rep > 1)
            else:
                end = self.n + t
                out = F.scaled_dot_product_attention(q, keys[:, :, :end].repeat_interleave(rep, 1),
                                                     values[:, :, :end].repeat_interleave(rep, 1),
                                                     attn_mask=self.masks[t], scale=scaling)
            return out.transpose(1, 2).contiguous(), None
        index = rule_pos + self.ar[:t]
        keys.index_copy_(2, index, k)
        values.index_copy_(2, index, v)
        allowed = (self.ar[None, :rule_len] <= index[:, None]).repeat(rep, 1)
        q = q.reshape(1, self.kv, rep * t, self.dim)
        out = F.scaled_dot_product_attention(q, keys[:, :, :rule_len], values[:, :, :rule_len],
                                             attn_mask=allowed[None, None], scale=scaling)
        return out.view(1, self.kv, rep, t, self.dim).reshape(1, self.heads, t, self.dim).transpose(1, 2).contiguous(), None

    def capture(self, key, fn, static):
        if key not in self.graphs:
            self.stream.wait_stream(th.cuda.current_stream())
            with th.cuda.stream(self.stream):
                for _ in range(2):
                    fn(static)
            th.cuda.current_stream().wait_stream(self.stream)
            graph = th.cuda.CUDAGraph()
            with th.cuda.graph(graph, pool=self.pool):
                out = fn(static)
            self.graphs[key] = static, graph, out
        return self.graphs[key]

    def prefill(self, size):
        if ("prefill", size) not in self.graphs and self.n:
            width = -(-(self.n + size) // 16) * 16
            mask = th.full((size, width), float("-inf"), dtype=self.m.dtype, device=self.device)
            mask[:, :self.n + size].masked_fill_(self.ar[None, :self.n + size] <= self.n + self.ar[:size, None], 0)
            self.masks[size] = mask[:, :self.n + size]

        def fn(s):
            h = self.m.model(input_ids=s["ids"], position_ids=(self.n + self.ar[:size])[None], use_cache=False,
                             rule_mode="prefill").last_hidden_state[0]
            return self.m.lm_head(h.index_select(0, s["last"])).float().argmax(-1)

        static = {"ids": th.zeros(1, size, dtype=th.long, device=self.device),
                  "last": th.zeros(1, dtype=th.long, device=self.device)}
        return self.capture(("prefill", size), fn, static)

    def step(self, tokens, length):
        def fn(s):
            h = self.m.model(input_ids=s["ids"], position_ids=(s["pos"] + self.ar[:tokens])[None], use_cache=False,
                             rule_mode="step", rule_pos=s["pos"], rule_len=length).last_hidden_state[0]
            return self.m.lm_head(h).float().argmax(-1)

        static = {"ids": th.zeros(1, tokens, dtype=th.long, device=self.device),
                  "pos": th.full((1,), length - tokens, dtype=th.long, device=self.device)}
        return self.capture(("step", tokens, length), fn, static)

    def lookup(self, seq):
        import numpy as np
        arr = np.asarray(seq)
        for size in (3, 2, 1):
            if len(arr) <= size + 1:
                continue
            windows = np.lib.stride_tricks.sliding_window_view(arr[:-1], size)
            hits = np.nonzero((windows == arr[-size:]).all(1))[0]
            if hits.size:
                cont = arr[hits[-1] + size:hits[-1] + size + DRAFT].tolist()
                return cont + cont[-1:] * (DRAFT - len(cont))
        return []

    def generate(self, prompt, ids):
        n = self.n
        if len(prompt) <= n or prompt[:n] != self.prefix:
            out = self.m.generate(input_ids=ids, attention_mask=th.ones_like(ids), do_sample=False,
                                  max_new_tokens=self.max_new, pad_token_id=self.pad)
            from u1_benchmark.batch_adapters import generated_ids
            return generated_ids(out[0, ids.shape[1]:].tolist(), list(self.eos))
        suffix = ids[:, n:]
        size = next(b for b in BUCKETS if b >= suffix.shape[1])
        length = n + size + 16
        static, graph, out = self.prefill(size)
        self.step(1, length)
        if self.draft:
            self.step(DRAFT + 1, length)
        static["ids"].zero_()
        static["ids"][:, :suffix.shape[1]] = suffix
        static["last"].fill_(suffix.shape[1] - 1)
        graph.replay()
        tokens, pos = [int(out)], n + suffix.shape[1]
        while tokens[-1] not in self.eos and len(tokens) < self.max_new:
            draft = self.lookup(prompt + tokens) if self.draft else []
            static, graph, out = self.step(DRAFT + 1 if draft else 1, length)
            static["ids"][0] = th.tensor(tokens[-1:] + draft)
            static["pos"].fill_(pos)
            graph.replay()
            pred = out.tolist()
            new = [pred[0]]
            while len(new) <= len(draft) and draft[len(new) - 1] == new[-1] and new[-1] not in self.eos:
                new.append(pred[len(new)])
            self.drafts[0] += len(new) - 1
            self.drafts[1] += bool(draft)
            pos += len(new)
            for token in new:
                tokens.append(token)
                if token in self.eos or len(tokens) == self.max_new:
                    break
        return tokens


def eager_mask(*args, dtype=th.float32, **kw):
    kw.pop("allow_is_causal_skip", None)
    mask = sdpa_mask(*args, allow_is_causal_skip=False, **kw)
    if mask is None:
        return None
    return th.zeros(mask.shape, dtype=dtype, device=mask.device).masked_fill_(~mask, th.finfo(dtype).min)


def cache_positions():
    from transformers.models.deberta import modeling_deberta as v1
    from transformers.models.deberta_v2 import modeling_deberta_v2 as v2

    for mod in (v1, v2):
        fn = mod.build_relative_position
        if hasattr(fn, "memo"):
            continue

        def cached(q, k, *args, fn=fn, memo={}, **kw):
            key = (q.size(-2), k.size(-2), q.device, args, tuple(kw.items()))
            if key not in memo:
                memo[key] = fn(q, k, *args, **kw)
            return memo[key]

        cached.memo = True
        mod.build_relative_position = cached


def linear16(self, x):
    return F.linear(x, self.w16, self.b16)


def last(h, x):
    return h[x["last"]][0] if "last" in x else h[-1]


def bucket(n):
    return next(b for b in BUCKETS if b >= n)


class Memo(nn.Module):
    def __init__(self, lin, rel):
        super().__init__()
        self.lin = lin
        self.ptr = rel.untyped_storage().data_ptr()
        self.cache = {}

    def forward(self, x):
        if x.untyped_storage().data_ptr() != self.ptr:
            return self.lin(x)
        key = (x.data_ptr(), x.shape)
        if key not in self.cache:
            self.cache[key] = self.lin(x)
        return self.cache[key].clone()


class Pack:
    """u6: откуда брать настоящие токены (take), куда их класть (put) и форма батча."""

    def __init__(self):
        self.take, self.put, self.shape = None, None, None


class PackedLayer(nn.Module):
    """Слой DeBERTa-v2 по настоящим токенам: проекции, LayerNorm и FFN по упакованным строкам.

    Внимание видит раскладку с паддингом, где строки паддинга нулевые; маска их и так выключает.
    Между слоями состояние идёт упакованным [T, d], первый слой упаковывает, последний распаковывает.
    """

    def __init__(self, layer, pack, first, last):
        super().__init__()
        self.layer, self.pack, self.first, self.last = layer, pack, first, last

    def unpack(self, h):
        b, n = self.pack.shape
        out = h.new_zeros(b * n + 1, h.shape[-1]).index_copy(0, self.pack.put, h)
        return out[:-1].view(b, n, -1)

    def forward(self, hidden_states, attention_mask, query_states=None, relative_pos=None, rel_embeddings=None,
                output_attentions=False):
        if self.pack.take is None or query_states is not None or output_attentions:
            return self.layer(hidden_states, attention_mask, query_states=query_states, relative_pos=relative_pos,
                              rel_embeddings=rel_embeddings, output_attentions=output_attentions)
        if self.first:
            padded = hidden_states
            h = hidden_states.reshape(-1, hidden_states.shape[-1]).index_select(0, self.pack.take)
        else:
            h, padded = hidden_states, self.unpack(hidden_states)
        att = self.layer.attention
        ctx, _ = att.self(padded, attention_mask, False, relative_pos=relative_pos, rel_embeddings=rel_embeddings)
        a = att.output(ctx.reshape(-1, ctx.shape[-1]).index_select(0, self.pack.take), h)
        out = self.layer.output(self.layer.intermediate(a), a)
        return (self.unpack(out) if self.last else out), None


class Fused(nn.Module):
    def __init__(self, lins):
        super().__init__()
        self.weight = nn.Parameter(th.cat([l.weight for l in lins]).detach())
        self.bias = None if lins[0].bias is None else nn.Parameter(th.cat([l.bias for l in lins]).detach())
        self.sizes = [l.out_features for l in lins]
        self.x, self.out = None, None


class Part(nn.Module):
    def __init__(self, fused, i):
        super().__init__()
        self.f = [fused]
        self.i = i
        start = sum(fused.sizes[:i])
        self.span = slice(start, start + fused.sizes[i])

    def forward(self, x):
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


def native(spec):
    spec = deepcopy(spec)
    e = spec["execution"]
    spec["adapter"], rules = e.pop("model"), e.pop("rules")
    e.pop("batch", None)
    if spec["adapter"] == "halo" and "c7" in rules:
        e["linear_attention"] = "fla"
    return spec


def create_preparer(spec):
    return native_preparer(native(spec))


def create(spec, directory):
    return Rules(spec, directory)

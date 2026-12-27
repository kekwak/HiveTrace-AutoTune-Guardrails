"""Declared native computation boundaries for team optimization rules.

These declarations describe supported integration points, not runtime proof.
Structural applicability must still be checked against the loaded model.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RuleCapability:
    target: str
    rules: tuple[str, ...]


CAPABILITIES = {
    "gliclass": RuleCapability("model.model.encoder_model", ("c12", "c8", "u4", "u1")),
    "gliner2_schema": RuleCapability("schema_encoder", ("c12", "c8", "u4", "u1")),
    "dual_head": RuleCapability("multi_head_classifier", ("c12", "u4", "u1")),
    "nandi_generation": RuleCapability("cached_generation", ("c12",)),
    "hf_sequence_classification": RuleCapability("classifier", ("c12", "c8", "u4", "u1")),
    "d3_decision": RuleCapability("system_one", ("c7", "c12")),
    "koala": RuleCapability("classifier", ("c12", "c8", "u4", "u1")),
    "llama": RuleCapability("classifier", ("c12", "c8", "u4", "u1")),
    "gliner": RuleCapability("encoder", ("c12", "c8", "c21", "u6", "u4", "u1")),
    "laya": RuleCapability("sdk_forward", ("c9", "u4", "u1")),
    "halo": RuleCapability("causal_scoring", ("c7", "u4", "u1")),
    "shield": RuleCapability("causal_scoring", ("c3", "c6", "u4", "u1")),
    "hive": RuleCapability("single_token_generation", ("c13", "c14", "u5", "c15", "u4", "u1")),
    "open": RuleCapability("generation", ("c4",)),
}

# Decoder (causal LM) backbones, including the Qwen3.5 backbone of d3_decision.
DECODERS = ("halo", "shield", "hive", "open", "d3_decision", "nandi_generation")


def capability(adapter: object) -> RuleCapability | None:
    """Return a declared boundary without guessing from a checkpoint name."""
    return CAPABILITIES.get(adapter) if isinstance(adapter, str) else None


SOURCE = {
    "repository": "kekwak/HiveTrace-AutoTune-Guardrails",
    "revision": "6a5f8fd4d8c0fd7a8ef7a987ba88b0633eb68184",
    "path": "results/u3_rules/RESULTS.md",
    "integration_gpu_verified": False,
}


GRAPH_LENGTH_BOUNDARY = {"halo": 2048, "hive": 2048}


def inference_buckets(spec):
    """Single-input rule scope; no examples or measured workload are implied."""
    limit = spec["preparation"]["limit"]
    adapter = spec["adapter"]
    boundary = GRAPH_LENGTH_BOUNDARY.get(adapter) if isinstance(adapter, str) else None
    if boundary and limit > boundary:
        return {"B1": {"min": 1, "max": boundary}, "B2": {"min": boundary + 1, "max": limit}}
    return {"B1": {"min": 1, "max": limit}}


def scope(adapter, rules, batch_size, length):
    """Shared request-level applicability; no input contents or GPU heuristics."""
    skipped = {}
    for rule in rules:
        if rule == "u1" and batch_size != 1:
            skipped[rule] = "Guardrail Tuner enables CUDA Graphs only for batch_size=1"
            continue
        if rule == "u6" and batch_size == 1:
            skipped[rule] = "Packing needs padded batches (batch_size > 1)"
        if (
            adapter in ("halo", "shield", "hive", "open")
            and batch_size != 1
            and rule not in ("c7", "u5")
        ):
            skipped[rule] = "Decoder tensor/generation rule supports batch_size=1 only"
        if rule == "u1" and adapter == "hive" and length > GRAPH_LENGTH_BOUNDARY[adapter]:
            skipped[rule] = "Hive CUDA graph scope ends at 2048 input tokens"
        if rule == "u1" and adapter == "halo" and length > GRAPH_LENGTH_BOUNDARY[adapter] and "c7" not in rules:
            skipped[rule] = "Long Halo CUDA graphs require a proven C7 path"
    return [r for r in rules if r not in skipped], skipped


def contract_exclusions(spec):
    """Rules whose native call boundary cannot preserve this declared task."""
    excluded = {}
    if (
        spec["adapter"] == "d3_decision"
        and spec.get("execution", {}).get("linear_attention") == "reference"
    ):
        excluded["c7"] = (
            "D3 C7 requires an already active native/FLA dispatch; "
            "the adapter cannot enable C7 from linear_attention=reference"
        )
    if spec["adapter"] == "hive" and spec["scoring"].get("max_new_tokens", 1) != 1:
        excluded.update(
            {
                "c13": "C13 requires max_new_tokens=1",
                "u4": "Hive U4 requires one-token generation; KV-cache output unsupported",
                "u1": "Hive U1 requires one-token generation; decode-step state unsupported",
                "c15": "C15 requires one-token scoring; cached decode steps unsupported",
            }
        )
    if spec["adapter"] == "nandi_generation":
        excluded["c12"] = (
            "Nandi C12 BF16 drift compounds over cached decode steps; v6 RTX 5090 runs "
            "changed 5-8 of 400 verdicts per cell (tolerance 4) with p95 reduction at most 8.1%"
        )
    elif spec["adapter"] in DECODERS:
        excluded["c12"] = (
            "C12 is limited to encoders: fused projections shift decoder logits "
            "and changed Nandi verdicts beyond tolerance"
        )
    return excluded


def propose(spec, features, comparison, grid, bounds):
    cap = capability(spec["adapter"])
    if cap is None:
        return None
    rules, skipped = list(cap.rules), {}
    if spec["execution"]["runtime"] != "eager":
        return {"rules": [], "skipped": {r: "Rules require native eager runtime" for r in rules}}
    for rule, reason in contract_exclusions(spec).items():
        if rule in rules:
            rules.remove(rule)
            skipped[rule] = reason
    for rule, allowed in (
        ("c8", features.get("relative_positions", False)),
        ("c7", features.get("linear_attention", False)),
        ("c9", comparison == "parameter"),
        ("c14", features.get("causal_attention", False)),
        ("c15", features.get("causal_attention", False)),
        ("c6", features.get("softcap_attention", False)),
        ("u6", features.get("packed_encoder", False)),
    ):
        if rule in rules and not allowed:
            rules.remove(rule)
            skipped[rule] = (
                "C9 requires comparison=parameter"
                if rule == "c9"
                else "Required structure is not declared by metadata"
            )
    cells = {}
    used = set()
    for bucket, sizes in grid.items():
        for size in sizes:
            active, excluded = scope(spec["adapter"], rules, size, bounds[bucket]["max"])
            used.update(active)
            cells[f"{bucket}x{size}"] = {"eligible": active, "skipped": excluded}
    for rule in list(rules):
        if rule not in used:
            rules.remove(rule)
            skipped[rule] = "No scheduled cell is within the rule scope"
    return {
        "rules": rules,
        "skipped": skipped,
        "source": dict(SOURCE),
        "applicability": {"adapter": spec["adapter"], "target": cap.target, "cells": cells},
        "warnings": (
            [
                "Historical runs contained verdict changes; v6 engineering/parameter allows "
                "at most 1% per cell and no unstable repeats"
            ]
            if spec["adapter"] in ("laya", "shield", "hive")
            else ["Historical Halo combination also included C2; this plan excludes it"]
            if spec["adapter"] == "halo"
            else []
        ),
    }

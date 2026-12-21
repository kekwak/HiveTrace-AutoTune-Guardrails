"""Generation shortcuts that preserve native token selection and parsing."""


def greedy_config(model, kwargs):
    config, _ = model._prepare_generation_config(
        kwargs.get("generation_config"),
        **{k: v for k, v in kwargs.items() if k != "generation_config"},
    )
    mode = config.get_generation_mode()
    if getattr(mode, "value", mode) != "greedy_search" or config.num_return_sequences != 1:
        raise ValueError("Generation rule requires greedy single-return generation")
    if config.return_dict_in_generate:
        raise ValueError("Native parser requires generated token IDs")
    if getattr(model.config, "is_encoder_decoder", False):
        raise ValueError("Generation rule requires a decoder-only model")
    return config


def safe_first_generate(original, model, tokenizer, **kwargs):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    from .adapters import parse_generated

    greedy_config(model, kwargs)
    ids = kwargs["input_ids"]
    if ids.shape[0] != 1:
        raise ValueError("C4 requires batch_size=1")
    safe = tokenizer.encode("safe", add_special_tokens=False)
    if len(safe) != 1:
        raise ValueError("C4 requires one unambiguous safe token")
    decoded = tokenizer.decode(safe, skip_special_tokens=True)
    if parse_generated(decoded, "open", 1)["label"] != "safe":
        raise ValueError("C4 safe token disagrees with native parser")
    initial_length = ids.shape[1]

    class SafeFirst(StoppingCriteria):
        def __call__(self, input_ids, scores, **unused):
            if input_ids.shape[1] != initial_length + 1:
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            return input_ids[:, -1] == safe[0]

    criteria = StoppingCriteriaList(list(kwargs.get("stopping_criteria") or []) + [SafeFirst()])
    return original(**{**kwargs, "stopping_criteria": criteria})


def single_token_generate(model, **kwargs):
    import torch
    from transformers import LogitsProcessorList

    config = greedy_config(model, kwargs)
    if config.max_new_tokens != 1 or kwargs["input_ids"].shape[0] != 1:
        raise ValueError("C13 requires one greedy token at batch_size=1")
    if (
        config.stop_strings
        or kwargs.get("stopping_criteria")
        or kwargs.get("prefix_allowed_tokens_fn")
    ):
        raise ValueError("C13 does not support custom stopping/prefix contracts")
    allowed = {
        "input_ids",
        "attention_mask",
        "do_sample",
        "max_new_tokens",
        "pad_token_id",
        "generation_config",
        "logits_processor",
    }
    if set(kwargs) - allowed:
        raise ValueError("C13 received unsupported generation arguments")
    ids = kwargs["input_ids"]
    config.max_length = ids.shape[1] + 1
    if config.min_new_tokens is not None:
        config.min_length = ids.shape[1] + config.min_new_tokens
    model._prepare_special_tokens(config, kwargs_has_attention_mask=True, device=ids.device)
    processors = model._get_logits_processor(
        generation_config=config,
        input_ids_seq_length=ids.shape[1],
        encoder_input_ids=ids,
        prefix_allowed_tokens_fn=None,
        logits_processor=kwargs.get("logits_processor") or LogitsProcessorList(),
        device=ids.device,
        model_kwargs={"attention_mask": kwargs["attention_mask"]},
    )
    # Native generation converts the last-token logits to FP32 before processors.
    logits = (
        model(
            input_ids=ids,
            attention_mask=kwargs["attention_mask"],
            use_cache=False,
            logits_to_keep=1,
            return_dict=True,
        )
        .logits[:, -1, :]
        .float()
    )
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Nonfinite single-token generation logits")
    token = processors(ids, logits).argmax(-1, keepdim=True)
    return torch.cat((ids, token), dim=-1)

"""Explicit tensor outputs for rule application, independent of checkpoint names."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RuleBoundary:
    target: object
    output_kind: str

    def tensors(self, output):
        if self.output_kind == "hidden":
            return output.last_hidden_state
        if self.output_kind == "logits":
            return output.logits
        if self.output_kind == "dual_head":
            return output["injection_logits"], output["safety_logits"]
        raise ValueError("Unsupported native tensor output")

    def restore(self, output):
        from transformers.modeling_outputs import BaseModelOutput, SequenceClassifierOutput
        if self.output_kind == "hidden":
            return BaseModelOutput(last_hidden_state=output)
        if self.output_kind == "logits":
            return SequenceClassifierOutput(logits=output)
        if self.output_kind == "dual_head":
            return {"injection_logits": output[0], "safety_logits": output[1]}
        raise ValueError("Unsupported native tensor output")

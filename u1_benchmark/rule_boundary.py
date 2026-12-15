"""Explicit tensor outputs for rule application, independent of checkpoint names."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RuleBoundary:
    target: object
    output_kind: str
    input_names: tuple[str, ...] = ("input_ids",)
    mask_names: tuple[str, ...] = ()
    output_fields: tuple[str, ...] = ()
    target_path: str = "model"

    def shape(self, values):
        inputs = [(name, values[name]) for name in self.input_names
                  if values.get(name) is not None]
        if len(inputs) != 1:
            raise ValueError("Optimized forward requires exactly one declared input")
        name, value = inputs[0]
        shape = tuple(value.shape)
        if len(shape) != (3 if name == "inputs_embeds" else 2) or min(shape) <= 0:
            raise ValueError("Invalid declared input shape")
        for mask in self.mask_names:
            if values.get(mask) is None or tuple(values[mask].shape) != shape[:2]:
                raise ValueError("Missing or incompatible declared mask: " + mask)
        return shape[:2]

    def declaration(self):
        return {"target": self.target_path, "inputs": list(self.input_names),
                "masks": list(self.mask_names), "output_kind": self.output_kind,
                "output_fields": list(self.output_fields)}

    def tensors(self, output):
        if self.output_fields:
            if self.output_kind != "hidden":
                raise ValueError("Declared output fields require a hidden boundary")
            return tuple(getattr(output, name) for name in self.output_fields)
        if self.output_kind == "hidden":
            return output.last_hidden_state
        if self.output_kind == "logits":
            return output.logits
        if self.output_kind == "dual_head":
            return output["injection_logits"], output["safety_logits"]
        raise ValueError("Unsupported native tensor output")

    def restore(self, output, *, return_dict=True):
        from transformers.modeling_outputs import BaseModelOutput, SequenceClassifierOutput
        if self.output_fields:
            if len(output) != len(self.output_fields):
                raise ValueError("Native tensor output cardinality changed")
            if not return_dict:
                return tuple(value for value in output if value is not None)
            return BaseModelOutput(**dict(zip(self.output_fields, output)))
        if self.output_kind == "hidden":
            return BaseModelOutput(last_hidden_state=output)
        if self.output_kind == "logits":
            return SequenceClassifierOutput(logits=output)
        if self.output_kind == "dual_head":
            return {"injection_logits": output[0], "safety_logits": output[1]}
        raise ValueError("Unsupported native tensor output")

"""Lazy registrations for native families; importing this module loads no SDK."""

from importlib import import_module

FAMILIES = {
    "gliclass": "gliclass_family",
    "gliner2_schema": "gliguard_family",
    "dual_head": "lunaris_family",
    "nandi_generation": "nandi_family",
}


def family(adapter):
    name = FAMILIES.get(adapter) if isinstance(adapter, str) else None
    return import_module("u1_benchmark." + name) if name else None

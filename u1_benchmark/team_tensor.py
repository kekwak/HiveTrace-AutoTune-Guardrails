"""Tensor-only compilation and explicitly scoped CUDA graph ownership."""

import time


def signature(values):
    import torch

    result = []
    for key, value in sorted(values.items()):
        if isinstance(value, torch.Tensor):
            part = ("tensor", tuple(value.shape), value.dtype, value.device, tuple(value.stride()))
        elif value is None or type(value) in (bool, int, float, str):
            part = ("constant", type(value).__name__, value)
        else:
            raise ValueError("Unsupported argument in optimized tensor boundary")
        result.append((key, part))
    return tuple(result)


class TensorPath:
    def __init__(self, forward, *, compile_enabled, graph_enabled, policy):
        import torch

        self.forward = forward
        self.graph_enabled = graph_enabled
        self.policy = policy
        self.compile_count = self.capture_count = self.calls = 0
        self.capture_seconds = 0.0
        self.graph_targets = set()
        self.graphs = {}
        self.pool = self.stream = None
        self.preparing = True
        if graph_enabled and not compile_enabled:
            raise ValueError("U1 requires U4")
        if graph_enabled and not torch.cuda.is_available():
            raise ValueError("Requested CUDA graphs require CUDA")
        if compile_enabled:
            from torch._dynamo.backends.registry import lookup_backend

            if torch._dynamo.config.suppress_errors:
                raise ValueError("Compile fallback must be disabled")
            backend = lookup_backend("inductor")

            def counted(graph, inputs):
                self.compile_count += 1
                self.graph_targets.update(
                    str(node.target) for node in graph.graph.nodes if node.op == "call_function"
                )
                return backend(graph, inputs)

            self.forward = torch.compile(forward, backend=counted, dynamic=True, fullgraph=True)

    def __call__(self, values):
        import torch
        from torch.utils._pytree import tree_map

        self.calls += 1
        if not self.graph_enabled:
            return self.forward(values)
        key = signature(values)
        if key not in self.graphs:
            if self.policy == "prepared" and not self.preparing:
                raise ValueError("New CUDA graph shape encountered outside preparation")
            if self.policy == "single":
                self.clear_graphs()
            started = time.monotonic()
            static = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in values.items()}
            # PyTorch permits out-of-order independent inference captures when
            # replays are serialized and outputs are cloned out of the pool.
            pool, stream = self.pool, self.stream
            if pool is None:
                pool, stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward(static)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                output = self.forward(static)
            self.graphs[key] = (static, graph, output, pool)
            self.pool, self.stream = pool, stream
            self.capture_count += 1
            self.capture_seconds += time.monotonic() - started
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            static, graph, output, _pool = self.graphs[key]
            for name, value in values.items():
                if isinstance(value, torch.Tensor):
                    static[name].copy_(value)
                    value.record_stream(self.stream)
            graph.replay()
            # Copy outputs out of the shared pool before any subsequent replay.
            result = tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, output)
            # Clones are allocated on this stream but consumed on the caller's.
            tree_map(
                lambda x: x.record_stream(caller) if isinstance(x, torch.Tensor) else None,
                result,
            )
        caller.wait_stream(self.stream)
        return result

    def clear_graphs(self):
        if self.graphs:
            import torch

            torch.cuda.synchronize()
            self.graphs.clear()
        self.pool = self.stream = None

    def close(self):
        self.clear_graphs()
        self.forward = None

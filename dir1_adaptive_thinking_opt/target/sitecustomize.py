"""Lazy zero-overhead SGLang 0.5.6.post2 compatibility shim for dense Qwen3 models.

Some builds of sglang.srt.layers.communicator
defines _LayerModeComputationContext(..., is_next_layer_sparse: bool) without a default value,
while dense sglang.srt.models.qwen3 calls LayerScatterModes.init_new(...) without passing
is_next_layer_sparse. This finder stays completely inert unless sglang.srt.layers.communicator
is imported, and supplies is_next_layer_sparse=False only when omitted by the caller.
"""
import functools
import importlib.abc
import inspect
import sys

from mve_ray_hook import install_optional_verifier_sdk_fallback


def patch_sglang_communicator(module) -> None:
    try:
        cls = getattr(module, "_LayerModeComputationContext", None)
        if cls is None or getattr(cls, "_mve_sparse_default_patched", False):
            return
        orig_init = cls.__init__
        sig = inspect.signature(orig_init)
        param = sig.parameters.get("is_next_layer_sparse")
        if param is None or param.default is not inspect.Parameter.empty:
            return

        @functools.wraps(orig_init)
        def _wrapped_init(self, *args, **kwargs):
            try:
                bound = sig.bind_partial(self, *args, **kwargs)
            except TypeError:
                return orig_init(self, *args, **kwargs)
            if "is_next_layer_sparse" not in bound.arguments:
                kwargs = dict(kwargs)
                kwargs["is_next_layer_sparse"] = False
            return orig_init(self, *args, **kwargs)

        cls.__init__ = _wrapped_init
        cls._mve_sparse_default_patched = True
    except Exception:
        pass


class _SGLangCommunicatorPatchFinder(importlib.abc.MetaPathFinder):
    _busy = False

    def find_spec(self, fullname, path, target=None):
        if fullname != "sglang.srt.layers.communicator" or self._busy:
            return None
        self._busy = True
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    orig_loader = spec.loader
                    orig_exec = getattr(orig_loader, "exec_module", None)
                    if callable(orig_exec):
                        class _PatchedLoader(importlib.abc.Loader):
                            def create_module(self, s):
                                return orig_loader.create_module(s) if hasattr(orig_loader, "create_module") else None

                            def exec_module(self, mod):
                                orig_exec(mod)
                                patch_sglang_communicator(mod)

                            def __getattr__(self, attr):
                                return getattr(orig_loader, attr)

                        spec.loader = _PatchedLoader()
                    return spec
            return None
        finally:
            self._busy = False


try:
    if "sglang.srt.layers.communicator" in sys.modules:
        patch_sglang_communicator(sys.modules["sglang.srt.layers.communicator"])
    elif not any(getattr(f, "_mve_sglang_comm_patch", False) for f in sys.meta_path):
        _finder = _SGLangCommunicatorPatchFinder()
        _finder._mve_sglang_comm_patch = True
        sys.meta_path.insert(0, _finder)
except Exception:
    pass

install_optional_verifier_sdk_fallback()

"""Install veRL registration without initializing CUDA in Ray's setup hook."""

from functools import wraps
import importlib
import importlib.abc
from importlib import _bootstrap
from importlib.util import LazyLoader, _LazyModule, spec_from_loader
import os
import sys
import threading
from time import sleep
from types import FunctionType, ModuleType


_AGENT_LOOP_PACKAGE = "verl.experimental.agent_loop"
_AGENT_LOOP_MODULE = f"{_AGENT_LOOP_PACKAGE}.agent_loop"
_CORE_ALGOS = "verl.trainer.ppo.core_algos"
_RAY_TRAINER = "verl.trainer.ppo.ray_trainer"
_MAIN_PPO = "verl.trainer.main_ppo"
_FSDP_CKPT_MODULES = frozenset({
    "verl.utils.checkpoint.fsdp_checkpoint_manager",
    "verl.workers.engine.fsdp.utils.checkpoint_manager",
})
_REGISTRATION_MODULES = (
    _AGENT_LOOP_MODULE,
    f"{_AGENT_LOOP_PACKAGE}.single_turn_agent_loop",
    _CORE_ALGOS,
)
_WATCHED_MODULES = {_AGENT_LOOP_MODULE, _CORE_ALGOS, _RAY_TRAINER, _MAIN_PPO}
_LOCK = threading.RLock()
_CONDITION = threading.Condition(_LOCK)
_TLS = threading.local()
_ADV_TLS = threading.local()
_MISSING = object()
_ACTIVATING_THREAD: int | None = None
_ACTIVATED = False
_INFLIGHT_VERL_IMPORTS: set[str] = set()
_INFLIGHT_VERL_WAITER: threading.Thread | None = None
_SEED_LOCK = threading.RLock()
_SEED_COND = threading.Condition(_SEED_LOCK)
_SEEDING_THREAD: int | None = None
_PENDING_TORCH_SEED: int | None = None
_TORCH_SEED_WAITER: threading.Thread | None = None


def _inside_import():
    return (getattr(_TLS, "finding", False) or getattr(_TLS, "loading", 0)
            or getattr(_TLS, "preparing", False) or getattr(_TLS, "activating", False))


def _module_namespace(module):
    try:
        namespace = object.__getattribute__(module, "__dict__")
    except Exception:
        return None
    return namespace if isinstance(namespace, dict) else None


def _lazy_loading_state(namespace):
    state = getattr(namespace.get("__spec__"), "loader_state", None)
    return state if isinstance(state, dict) and state.get("is_loading") else None


def _is_initializing(namespace):
    if getattr(namespace.get("__spec__"), "_initializing", False):
        return True
    state = _lazy_loading_state(namespace)
    if state is None:
        return False
    # Some CPython releases leave is_loading set. Their lazy lock is held
    # until materialization, including restoring the module class, is complete.
    lock = state.get("lock")
    if (lock is None or "__class__" not in state or lock._is_owned()
            or not lock.acquire(blocking=False)):
        return True
    lock.release()
    return False


def _is_pending_module(module, namespace):
    return type(module) not in (ModuleType, _RegistryModule) or _is_initializing(namespace)


def _owns_verl_import(thread_id):
    # Inspect existing locks without acquiring importlib's global import lock.
    for name, ref in tuple(_bootstrap._module_locks.items()):
        if name == "verl" or name.startswith("verl."):
            if getattr(ref(), "owner", None) == thread_id:
                return True
    for name in _INFLIGHT_VERL_IMPORTS:
        namespace = _module_namespace(sys.modules.get(name))
        state = _lazy_loading_state(namespace) if namespace is not None else None
        if state is not None and state.get("lock") is not None and state["lock"]._is_owned():
            return True
    return False


def _wait_for_inflight_verl_imports():
    with _CONDITION:
        while _INFLIGHT_VERL_IMPORTS and threading.current_thread() is not _INFLIGHT_VERL_WAITER:
            if _inside_import() or _owns_verl_import(threading.get_ident()):
                # The completion thread may be waiting for this very import.
                return False
            _CONDITION.wait()
    return True


def _ensure_activated(*, entrypoint=False):
    global _ACTIVATED, _ACTIVATING_THREAD
    if _inside_import():
        return
    if not _wait_for_inflight_verl_imports():
        if not entrypoint:
            return
        # A call in an importing module cannot wait for its own body to exit.
        # It can still activate once the registry definitions themselves are ready.
        for name in _REGISTRATION_MODULES:
            namespace = _module_namespace(sys.modules.get(name))
            if namespace is not None and _is_initializing(namespace) and not namespace.get("_mve_exec_complete"):
                return

    thread_id = threading.get_ident()
    with _CONDITION:
        if _ACTIVATED or _ACTIVATING_THREAD == thread_id:
            return

    # Resolve prerequisites before claiming registration. Another thread can reach
    # this point while it still holds a module lock for one of those prerequisites.
    _TLS.preparing = True
    try:
        trainer = importlib.import_module("run_target_train")
        for name in _REGISTRATION_MODULES:
            module = sys.modules.get(name)
            namespace = _module_namespace(module)
            if namespace is None or (
                _is_initializing(namespace)
                and not namespace.get("_mve_exec_complete")
            ):
                importlib.import_module(name)
            elif not namespace.get("_mve_exec_complete") and _is_pending_module(module, namespace):
                # Setup has already returned, so deliberately materialize it here.
                getattr(module, "__name__")
    except BaseException:
        _install_cached_wrappers()
        raise
    finally:
        _TLS.preparing = False

    with _CONDITION:
        while not _ACTIVATED and _ACTIVATING_THREAD is not None:
            _CONDITION.wait()
        if _ACTIVATED:
            return
        _ACTIVATING_THREAD = thread_id

    succeeded = False
    _TLS.activating = True
    try:
        trainer.register_verl()
        succeeded = True
    except BaseException:
        _install_cached_wrappers()
        raise
    finally:
        _TLS.activating = False
        with _CONDITION:
            _ACTIVATED = succeeded
            _ACTIVATING_THREAD = None
            _CONDITION.notify_all()
    _try_apply_pending_torch_seed_if_ready()


def _wrap_entrypoint(original):
    if not callable(original) or getattr(original, "_mve_lazy", False):
        return original

    @wraps(original)
    def activate_then_call(*args, **kwargs):
        _ensure_activated(entrypoint=True)
        return original(*args, **kwargs)

    activate_then_call._mve_lazy = True
    return activate_then_call


class _RegistryModule(ModuleType):
    def __getattribute__(self, name):
        if name in {"compute_advantage", "get_adv_estimator_fn", "ADV_ESTIMATOR_REGISTRY",
                    "AgentLoopWorker", "AgentLoopManager"}:
            module_name = object.__getattribute__(self, "__name__")
            if module_name in _INFLIGHT_VERL_IMPORTS and not _wait_for_inflight_verl_imports():
                _install_lazy_hooks_on_loaded_module(module_name, self)
                return super().__getattribute__(name)
        if name == "_agent_loop_registry":
            _ensure_activated()
        if name == "compute_advantage":
            # Attribute reads wait for active registration, but a cached alias can
            # still be captured before setup is complete and activate on first call.
            with _CONDITION:
                while not _inside_import() and _ACTIVATING_THREAD is not None:
                    _CONDITION.wait()
        if name in {"compute_advantage", "get_adv_estimator_fn", "AgentLoopWorker", "AgentLoopManager"}:
            _install_lazy_hooks_on_loaded_module(module_name, self)
        return super().__getattribute__(name)


def _bridge_call(data, delegate, /, *args, **kwargs):
    previous = getattr(_ADV_TLS, "non_tensor_batch", _MISSING)
    _ADV_TLS.non_tensor_batch = getattr(data, "non_tensor_batch", None)
    try:
        return delegate(*args, **kwargs)
    finally:
        if previous is _MISSING:
            del _ADV_TLS.non_tensor_batch
        else:
            _ADV_TLS.non_tensor_batch = previous


def _rebind_aliases(original, replacement):
    if original is replacement:
        return
    for module in list(sys.modules.values()):
        namespace = _module_namespace(module)
        if namespace is None or _is_pending_module(module, namespace):
            continue
        for key, value in namespace.copy().items():
            if value is original:
                with _LOCK:
                    if namespace.get(key) is original:
                        namespace[key] = replacement


def _trampoline_code(dispatch_key, closure_size):
    body = f"return {dispatch_key}(*args, **kwargs)"
    source = f"def trampoline(*args, **kwargs):\n    {body}\n"
    if closure_size:
        cells = [f"cell_{index}" for index in range(closure_size)]
        bindings = "".join(f"    {cell} = None\n" for cell in cells)
        source = (f"def factory():\n{bindings}    def trampoline(*args, **kwargs):\n"
                  f"        nonlocal {', '.join(cells)}\n        {body}\n    return trampoline\n"
                  "trampoline = factory()\n")
    namespace = {}
    exec(source, namespace)
    return namespace["trampoline"].__code__


def _install_function_hook(namespace, name):
    is_compute = name == "compute_advantage"
    with _LOCK:
        function = namespace.get(name)
        if (not callable(function) or getattr(function, "_mve_code_patched", False)
                or getattr(function, "_mve_lazy", False) or getattr(function, "_mve_bridged", False)):
            return
        original = function
        if isinstance(function, FunctionType):
            original = FunctionType(function.__code__, function.__globals__, function.__name__,
                                    function.__defaults__, function.__closure__)
            original.__kwdefaults__ = function.__kwdefaults__
            original.__dict__.update(function.__dict__)
            original.__qualname__ = function.__qualname__

        def call_original(*args, **kwargs):
            _ensure_activated(entrypoint=True)
            if is_compute and not _ACTIVATED:
                raise RuntimeError("compute_advantage called during MVE registration")
            _try_apply_pending_torch_seed_if_ready()
            return original(*args, **kwargs)

        @wraps(original)
        def dispatch(*args, **kwargs):
            if is_compute:
                data = args[0] if args else kwargs.get("data")
                return _bridge_call(data, call_original, *args, **kwargs)
            return call_original(*args, **kwargs)

        if isinstance(function, FunctionType):
            key = f"__mve_dispatch_{id(function)}__"
            code = _trampoline_code(key, len(function.__closure__ or ()))
            function.__globals__[key] = dispatch
            function.__code__ = code
            function.__defaults__ = None
            function.__kwdefaults__ = None
            function.__wrapped__ = original
            function._mve_code_patched = True
            entrypoint = function
        else:
            entrypoint = dispatch
            namespace[name] = entrypoint
        entrypoint._mve_lazy = True
        if is_compute:
            entrypoint._mve_bridged = True
    if entrypoint is not function:
        _rebind_aliases(function, entrypoint)


def _install_lazy_hooks_on_loaded_module(name, module):
    namespace = _module_namespace(module)
    if name in {_AGENT_LOOP_MODULE, _CORE_ALGOS, _RAY_TRAINER} and type(module) in (ModuleType, _LazyModule):
        object.__setattr__(module, "__class__", _RegistryModule)
    if name == _AGENT_LOOP_MODULE:
        for entry in ("AgentLoopManager", "AgentLoopWorker"):
            cls = namespace.get(entry)
            # Some veRL releases expose a Ray ActorClass in place of the worker class.
            cls = getattr(getattr(cls, "__ray_metadata__", None), "modified_class", cls)
            if isinstance(cls, type):
                original = cls.__init__
                wrapped = _wrap_entrypoint(original)
                if wrapped is not original:
                    cls.__init__ = wrapped
    elif name == _CORE_ALGOS:
        _install_function_hook(namespace, "get_adv_estimator_fn")
    elif name == _RAY_TRAINER:
        _install_function_hook(namespace, "compute_advantage")
    elif name == _MAIN_PPO and "available_physical_cores" in namespace:
        namespace["available_physical_cores"] = lambda: 1


def _wrap_spec_loader(spec):
    loader = getattr(spec, "loader", None)
    if isinstance(loader, LazyLoader):
        if not isinstance(loader.loader, _PostImportLoader):
            loader.loader = _PostImportLoader(loader.loader)
    elif not isinstance(loader, _PostImportLoader) and callable(getattr(loader, "exec_module", None)):
        spec.loader = _PostImportLoader(loader)


def _install_cached_wrappers():
    inflight = set()
    for name in _WATCHED_MODULES | {_AGENT_LOOP_PACKAGE, *_REGISTRATION_MODULES, "torch", *_FSDP_CKPT_MODULES}:
        module = sys.modules.get(name)
        namespace = _module_namespace(module)
        if namespace is None:
            continue
        if _is_initializing(namespace):
            if name != "torch" and not namespace.get("_mve_exec_managed"):
                inflight.add(name)
        elif _is_pending_module(module, namespace):
            _wrap_spec_loader(namespace.get("__spec__"))
        elif name in _WATCHED_MODULES:
            _install_lazy_hooks_on_loaded_module(name, module)
        elif name in _FSDP_CKPT_MODULES:
            patch_fsdp_checkpoint_manager(module)
    if inflight:
        _track_inflight_verl_imports(inflight)


def _wait_for_module_import(name, module):
    while sys.modules.get(name) is module:
        importlib.import_module(name)
        namespace = _module_namespace(module)
        if namespace is None or not _is_initializing(namespace):
            return
        sleep(0.001)


def _finish_inflight_verl_imports():
    global _INFLIGHT_VERL_WAITER
    while True:
        with _CONDITION:
            names = _INFLIGHT_VERL_IMPORTS.copy()
            if not names:
                _INFLIGHT_VERL_WAITER = None
                return
        try:
            for name in sorted(names):
                try:
                    module = sys.modules.get(name)
                    # Observe only the import that was already running at setup time.
                    while module is not None and sys.modules.get(name) is module:
                        namespace = _module_namespace(module)
                        if namespace is None:
                            break
                        if not _is_initializing(namespace):
                            if not _is_pending_module(module, namespace):
                                if name in _FSDP_CKPT_MODULES:
                                    patch_fsdp_checkpoint_manager(module)
                                else:
                                    _install_lazy_hooks_on_loaded_module(name, module)
                            break
                        sleep(0.001)
                except Exception:
                    # Isolate failures per module so sibling inflight modules are still patched.
                    pass
        finally:
            with _CONDITION:
                _INFLIGHT_VERL_IMPORTS.difference_update(names)
                _CONDITION.notify_all()


def _track_inflight_verl_imports(names):
    global _INFLIGHT_VERL_WAITER
    with _CONDITION:
        _INFLIGHT_VERL_IMPORTS.update(names)
    for name in names & (_WATCHED_MODULES | _FSDP_CKPT_MODULES):
        module = sys.modules.get(name)
        if type(module) is ModuleType:
            if name in _FSDP_CKPT_MODULES:
                patch_fsdp_checkpoint_manager(module)
            else:
                _install_lazy_hooks_on_loaded_module(name, module)
    with _CONDITION:
        if _INFLIGHT_VERL_WAITER is not None:
            return
        waiter = threading.Thread(target=_finish_inflight_verl_imports, daemon=True)
        _INFLIGHT_VERL_WAITER = waiter
    try:
        waiter.start()
    except RuntimeError:
        with _CONDITION:
            _INFLIGHT_VERL_IMPORTS.clear()
            _INFLIGHT_VERL_WAITER = None
            _CONDITION.notify_all()
        raise


def seed_torch_when_ready(seed):
    global _PENDING_TORCH_SEED
    seed = int(seed)
    with _SEED_COND:
        _PENDING_TORCH_SEED = seed
    with _LOCK:
        if _FINDER not in sys.meta_path:
            sys.meta_path.insert(0, _FINDER)


def _wait_for_torch_import(module):
    global _TORCH_SEED_WAITER
    try:
        if sys.modules.get("torch") is module:
            _wait_for_module_import("torch", module)
            _try_apply_pending_torch_seed_if_ready()
    except Exception:
        # A failed Torch import leaves the seed available for the next import.
        pass
    finally:
        with _SEED_COND:
            _TORCH_SEED_WAITER = None


def _start_torch_seed_waiter(module):
    global _TORCH_SEED_WAITER
    waiter = threading.Thread(target=_wait_for_torch_import, args=(module,), daemon=True)
    with _SEED_COND:
        if _TORCH_SEED_WAITER is not None or _PENDING_TORCH_SEED is None:
            return
        _TORCH_SEED_WAITER = waiter
    try:
        waiter.start()
    except RuntimeError:
        with _SEED_COND:
            _TORCH_SEED_WAITER = None


def _try_apply_pending_torch_seed_if_ready():
    global _PENDING_TORCH_SEED, _SEEDING_THREAD
    with _LOCK:
        if not _ACTIVATED:
            return

    thread_id = threading.get_ident()
    with _SEED_COND:
        while _SEEDING_THREAD is not None and _SEEDING_THREAD != thread_id:
            _SEED_COND.wait()
        if _SEEDING_THREAD == thread_id or _PENDING_TORCH_SEED is None:
            return
        module = sys.modules.get("torch")
        namespace = _module_namespace(module)
        if namespace is None:
            return
        initializing = _is_initializing(namespace)
        if not initializing:
            if _is_pending_module(module, namespace):
                return
            manual_seed = namespace.get("manual_seed")
            if not callable(manual_seed):
                return
            seed = _PENDING_TORCH_SEED
            _SEEDING_THREAD = thread_id
    if initializing:
        # Never wait on the module lock from the activation or execution path.
        _start_torch_seed_waiter(module)
        return
    succeeded = False
    try:
        manual_seed(seed)
        succeeded = True
    except Exception:
        pass
    finally:
        with _SEED_COND:
            if succeeded and _PENDING_TORCH_SEED == seed:
                _PENDING_TORCH_SEED = None
            _SEEDING_THREAD = None
            _SEED_COND.notify_all()


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        namespace = _module_namespace(module)
        name = namespace["__name__"]
        namespace["_mve_exec_managed"] = True
        if name == "torch":
            self._loader.exec_module(module)
            namespace["_mve_exec_complete"] = True
            _try_apply_pending_torch_seed_if_ready()
            return
        if name in _FSDP_CKPT_MODULES:
            self._loader.exec_module(module)
            namespace["_mve_exec_complete"] = True
            patch_fsdp_checkpoint_manager(module)
            return

        depth = getattr(_TLS, "loading", 0)
        _TLS.loading = depth + 1
        try:
            self._loader.exec_module(module)
            namespace["_mve_exec_complete"] = True
            _install_lazy_hooks_on_loaded_module(name, module)
        finally:
            _TLS.loading = depth
        # The agent-loop package re-exports sibling classes used by the trainer.
        # Wait for that package, and for any enclosing watched import, to finish.
        if name in _WATCHED_MODULES or (name == _AGENT_LOOP_PACKAGE and _AGENT_LOOP_MODULE in sys.modules):
            _ensure_activated()

    def __getattr__(self, name):
        return getattr(self._loader, name)


class _VeRLFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _WATCHED_MODULES and fullname not in {_AGENT_LOOP_PACKAGE, "torch", *_FSDP_CKPT_MODULES}:
            return None
        # Downstream finders run under Python's import lock. Nested callbacks may
        # install wrappers, but must return before waiting for registration.
        was_finding = getattr(_TLS, "finding", False)
        _TLS.finding = True
        try:
            for finder in tuple(sys.meta_path):
                find_spec = getattr(finder, "find_spec", None)
                if finder is self or find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None:
                    _wrap_spec_loader(spec)
                    return spec
        finally:
            _TLS.finding = was_finding
        return None


_FINDER = _VeRLFinder()


class _UnavailableVerifierSdkSymbol:
    def __init__(self, *args, **kwargs):
        raise ModuleNotFoundError(
            f"{os.environ.get('MVE_OPTIONAL_VERIFIER_SDK')} is not installed "
            "(only required by unused VerifierSystemRewardManager)",
            name=os.environ.get("MVE_OPTIONAL_VERIFIER_SDK"),
        )


def _missing_verifier_sdk_symbol(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _UnavailableVerifierSdkSymbol


class _OptionalVerifierSdkFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        root = os.environ.get("MVE_OPTIONAL_VERIFIER_SDK", "").strip()
        if not root:
            return None
        if fullname != root and not fullname.startswith(f"{root}."):
            return None
        if getattr(_TLS, "probing_verifier_sdk", False):
            return None

        _TLS.probing_verifier_sdk = True
        try:
            # Providers can be added after the fallback was moved to the end.
            for finder in list(sys.meta_path):
                if finder is not self and hasattr(finder, "find_spec"):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None:
                        return spec
        finally:
            _TLS.probing_verifier_sdk = False

        parent = sys.modules.get(root)
        if fullname != root and parent is not None:
            if not (_module_namespace(parent) or {}).get("_mve_verifier_sdk_stub", False):
                return None
        return spec_from_loader(fullname, self, is_package=True)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module._mve_verifier_sdk_stub = True
        module.__getattr__ = _missing_verifier_sdk_symbol


_OPTIONAL_VERIFIER_SDK_FINDER = _OptionalVerifierSdkFinder()

_CKPT_SAVE_TLS = threading.local()
_LIBC_HANDLE = _MISSING
_LOW_MEM_SAVE_COUNT = 0


def _trim_host_memory(empty_cuda: bool = False) -> None:
    global _LIBC_HANDLE
    import gc

    gc.collect()
    if empty_cuda:
        torch_mod = sys.modules.get("torch")
        cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
        if cuda_mod is not None and callable(getattr(cuda_mod, "is_initialized", None)):
            try:
                if cuda_mod.is_initialized():
                    cuda_mod.empty_cache()
            except Exception:
                pass
    if _LIBC_HANDLE is _MISSING:
        try:
            import ctypes

            _LIBC_HANDLE = ctypes.CDLL("libc.so.6")
        except Exception:
            _LIBC_HANDLE = None
    if _LIBC_HANDLE is not None and hasattr(_LIBC_HANDLE, "malloc_trim"):
        try:
            _LIBC_HANDLE.malloc_trim(0)
        except Exception:
            pass


def _parse_proc_mounts(mounts_text: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for ln in mounts_text.splitlines():
        parts = ln.split()
        if len(parts) >= 3:
            mnt = parts[1].replace("\\040", " ")
            mnt_norm = "/" if mnt == "/" else mnt.rstrip("/")
            entries.append((mnt_norm, parts[2].lower()))
    # Longest mountpoint prefix wins so /tmp on disk under / beats or loses to a dedicated /tmp tmpfs accurately.
    entries.sort(key=lambda item: len(item[0]), reverse=True)
    return entries


def _is_disallowed_scratch_fs(p_real: str, mount_entries: list[tuple[str, str]]) -> bool:
    for mnt, fstype in mount_entries:
        matched = (mnt == "/") or (p_real == mnt) or p_real.startswith(mnt + "/")
        if matched:
            return (
                "fuse" in fstype
                or fstype in {"tmpfs", "ramfs", "nfs", "nfs4", "cifs", "ossfs", "9p", "lustre", "ceph"}
            )
    return True


def _resolve_local_ckpt_scratch(
    min_free_bytes: int = 8 * (1024**3),
    mounts_file: str = "/proc/mounts",
) -> str | None:
    import shutil

    if min_free_bytes < 8 * (1024**3):
        min_free_bytes = 8 * (1024**3)
    mount_entries: list[tuple[str, str]] = []
    if sys.platform.startswith("linux"):
        if not mounts_file or not os.path.isfile(mounts_file):
            return None
        try:
            with open(mounts_file, encoding="utf-8", errors="ignore") as mfh:
                mount_entries = _parse_proc_mounts(mfh.read())
        except OSError:
            return None
        if not mount_entries:
            return None
    elif mounts_file and os.path.isfile(mounts_file):
        try:
            with open(mounts_file, encoding="utf-8", errors="ignore") as mfh:
                mount_entries = _parse_proc_mounts(mfh.read())
        except OSError:
            return None
        if not mount_entries:
            return None

    cands = []
    env_d = os.environ.get("MVE_LOCAL_CKPT_SCRATCH", "").strip()
    if env_d:
        cands.append(env_d)
    cands.extend(["/tmp", "/var/tmp", "/sls-log"])
    for cand in cands:
        if not cand or not os.path.isdir(cand) or not os.access(cand, os.W_OK | os.X_OK):
            continue
        real_d = os.path.realpath(cand)
        if mount_entries and _is_disallowed_scratch_fs(real_d, mount_entries):
            continue
        try:
            if shutil.disk_usage(real_d).free >= min_free_bytes:
                return real_d
        except OSError:
            continue
    return None


def _drop_fd_page_cache(fd: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _offload_ckpt_val_to_cpu(v, my_rank: int, cpu_mesh_cache: dict):
    import copy
    import torch

    dtensor_cls = None
    for dt_mod_name in ("torch.distributed.tensor", "torch.distributed._tensor"):
        dt_mod = sys.modules.get(dt_mod_name)
        if dt_mod is None:
            try:
                dt_mod = importlib.import_module(dt_mod_name)
            except ImportError:
                continue
        dtensor_cls = getattr(dt_mod, "DTensor", None)
        if dtensor_cls is not None:
            break

    if dtensor_cls is not None and isinstance(v, dtensor_cls):
        loc = v._local_tensor.detach().contiguous()
        cpu_loc = loc.to(device="cpu", copy=True) if loc.device.type != "cpu" else loc.clone()
        dm = v.device_mesh
        dm_key = id(dm)
        cpu_dm = cpu_mesh_cache.get(dm_key)
        if cpu_dm is None:
            mesh_t = dm.mesh.detach()
            mesh_cpu = mesh_t.to(device="cpu", copy=True) if mesh_t.device.type != "cpu" else mesh_t.clone()
            dm_cls = type(dm)
            try:
                cpu_dm = dm_cls("cpu", mesh_cpu, mesh_dim_names=dm.mesh_dim_names, _init_backend=False)
            except TypeError:
                cpu_dm = object.__new__(dm_cls)
                cpu_dm.__dict__.update(dm.__dict__)
                cpu_dm.device_type = "cpu"
                cpu_dm.mesh = mesh_cpu
            cpu_mesh_cache[dm_key] = cpu_dm
        return dtensor_cls.from_local(
            cpu_loc,
            cpu_dm,
            v.placements,
            run_check=False,
            shape=v.shape,
            stride=v.stride(),
        )

    if callable(getattr(v, "local_shards", None)):
        raise TypeError(f"Unsupported ShardedTensor entry {type(v)!r} for standalone FSDPModelMerger")

    if isinstance(v, torch.Tensor):
        vt = v.detach().contiguous()
        return vt.to(device="cpu", copy=True) if vt.device.type != "cpu" else vt.clone()
    if isinstance(v, dict):
        out_d = type(v)()
        for k_sub, v_sub in v.items():
            out_d[k_sub] = _offload_ckpt_val_to_cpu(v_sub, my_rank, cpu_mesh_cache)
        return out_d
    return v


def _move_sharded_state_dict_to_cpu_pop(sd: dict, my_rank: int) -> dict:
    keys = list(sd.keys())
    cpu_sd = type(sd)()
    cpu_mesh_cache: dict = {}
    for k in keys:
        val = sd.pop(k)
        cpu_sd[k] = _offload_ckpt_val_to_cpu(val, my_rank, cpu_mesh_cache)
        del val
    _trim_host_memory(empty_cuda=True)
    return cpu_sd


def _write_all_raw(wfh, data: bytes | memoryview, dst_path: str, base_offset: int) -> int:
    mv = memoryview(data)
    total = len(mv)
    off = 0
    while off < total:
        n_written = wfh.write(mv[off:])
        if n_written is None or n_written <= 0:
            raise OSError(f"Short/zero raw write to {dst_path} at byte offset {base_offset + off}/{base_offset + total}")
        off += int(n_written)
    return off


def _save_state_dict_via_local_tmp(orig_torch_save, cpu_sd: dict, dst_path: str, my_rank: int, *args, **kwargs) -> None:
    import tempfile

    scratch_d = _resolve_local_ckpt_scratch()
    prev_raw = getattr(_CKPT_SAVE_TLS, "in_raw_save", False)
    if scratch_d is None:
        raise RuntimeError(
            "Low-RAM FSDP checkpoint save requires >=8 GiB free on a non-tmpfs non-FUSE local POSIX scratch directory "
            "(checked MVE_LOCAL_CKPT_SCRATCH, /tmp, /var/tmp, /sls-log)"
        )

    fd, tmp_local = tempfile.mkstemp(prefix=f".mve_ckpt_r{my_rank}_", suffix=".pt", dir=scratch_d)
    os.close(fd)
    try:
        _CKPT_SAVE_TLS.in_raw_save = True
        try:
            orig_torch_save(cpu_sd, tmp_local, *args, **kwargs)
        finally:
            _CKPT_SAVE_TLS.in_raw_save = prev_raw

        tfd = os.open(tmp_local, os.O_RDONLY)
        try:
            exp_size = os.fstat(tfd).st_size
            _drop_fd_page_cache(tfd)
        finally:
            os.close(tfd)

        if exp_size <= 0:
            raise RuntimeError(f"Serialized empty FSDP model shard in temporary scratch file: {tmp_local}")

        # Release the entire ~4.10 GiB Python state_dict from host RSS before streaming to the destination.
        cpu_sd.clear()
        _trim_host_memory(empty_cuda=False)

        chunk_bytes = 8 * 1024 * 1024
        copied = 0
        with open(tmp_local, "rb", buffering=0) as rfh:
            rfd = rfh.fileno()
            with open(dst_path, "wb", buffering=0) as wfh:
                wfd = wfh.fileno()
                while True:
                    buf = rfh.read(chunk_bytes)
                    if not buf:
                        break
                    copied += _write_all_raw(wfh, buf, dst_path, copied)
                    _drop_fd_page_cache(rfd)
                    _drop_fd_page_cache(wfd)
                os.fsync(wfd)
                _drop_fd_page_cache(wfd)
            _drop_fd_page_cache(rfd)
        dst_size = os.path.getsize(dst_path)
        if copied != exp_size or dst_size != exp_size:
            raise RuntimeError(
                f"Corrupted/short checkpoint stream copy to {dst_path}: copied={copied}, dst_size={dst_size}, expected={exp_size}"
            )
        global _LOW_MEM_SAVE_COUNT
        _LOW_MEM_SAVE_COUNT += 1
    finally:
        try:
            os.unlink(tmp_local)
        except OSError:
            pass


def patch_fsdp_checkpoint_manager(module) -> None:
    if module is None:
        return
    cls = getattr(module, "FSDPCheckpointManager", None)
    if cls is None or getattr(cls, "_mve_low_mem_ckpt_patched", False):
        return
    orig_save_ckpt = getattr(cls, "save_checkpoint", None)
    orig_sharded_cfg = getattr(module, "ShardedStateDictConfig", None)
    torch_mod = getattr(module, "torch", None) or sys.modules.get("torch")
    if not callable(orig_save_ckpt) or not callable(orig_sharded_cfg) or torch_mod is None:
        return

    import inspect

    cfg_sig = inspect.signature(orig_sharded_cfg)

    @wraps(orig_sharded_cfg)
    def _mve_sharded_state_dict_cfg(*args, **kwargs):
        if getattr(_CKPT_SAVE_TLS, "active_manager", None) is not None:
            try:
                bound = cfg_sig.bind_partial(*args, **kwargs)
                bound.arguments["offload_to_cpu"] = False
                return orig_sharded_cfg(*bound.args, **bound.kwargs)
            except TypeError:
                kwargs = dict(kwargs)
                kwargs["offload_to_cpu"] = False
        return orig_sharded_cfg(*args, **kwargs)

    if not getattr(torch_mod.save, "_mve_low_mem_ckpt_wrapped", False):
        orig_torch_save = torch_mod.save

        @wraps(orig_torch_save)
        def _mve_ckpt_torch_save(obj, f, *args, **kwargs):
            mgr = getattr(_CKPT_SAVE_TLS, "active_manager", None)
            if (
                mgr is None
                or getattr(_CKPT_SAVE_TLS, "in_raw_save", False)
                or not isinstance(obj, dict)
                or not isinstance(f, (str, os.PathLike))
            ):
                return orig_torch_save(obj, f, *args, **kwargs)
            f_str = os.fspath(f)
            ws = int(getattr(mgr, "world_size", 1))
            my_rank = int(getattr(mgr, "rank", 0))
            if os.path.basename(f_str) != f"model_world_size_{ws}_rank_{my_rank}.pt":
                return orig_torch_save(obj, f, *args, **kwargs)

            dist_mod = getattr(torch_mod, "distributed", None)
            use_dist = (
                ws > 1
                and dist_mod is not None
                and callable(getattr(dist_mod, "is_initialized", None))
                and dist_mod.is_initialized()
            )
            if not use_dist:
                cpu_sd = _move_sharded_state_dict_to_cpu_pop(obj, my_rank)
                _save_state_dict_via_local_tmp(orig_torch_save, cpu_sd, f_str, my_rank, *args, **kwargs)
                del cpu_sd
                _trim_host_memory(empty_cuda=False)
                return None

            for turn in range(ws):
                err_box = [None]
                caught_exc: BaseException | None = None
                if turn == my_rank:
                    try:
                        cpu_sd = _move_sharded_state_dict_to_cpu_pop(obj, my_rank)
                        _save_state_dict_via_local_tmp(orig_torch_save, cpu_sd, f_str, my_rank, *args, **kwargs)
                        del cpu_sd
                        _trim_host_memory(empty_cuda=False)
                    except BaseException as exc:
                        caught_exc = exc
                        err_box[0] = f"Rank {my_rank} serialized FSDP checkpoint save failed: {type(exc).__name__}: {exc}"
                dist_mod.broadcast_object_list(err_box, src=turn)
                if caught_exc is not None:
                    raise caught_exc
                if err_box[0] is not None:
                    raise RuntimeError(err_box[0])
                dist_mod.barrier()
            return None

        _mve_ckpt_torch_save._mve_low_mem_ckpt_wrapped = True
        _mve_ckpt_torch_save._mve_orig_torch_save = orig_torch_save
        torch_mod.save = _mve_ckpt_torch_save

    @wraps(orig_save_ckpt)
    def _mve_low_mem_save_checkpoint(self, local_path, *args, **kwargs):
        if local_path is None or os.environ.get("MVE_DISABLE_LOW_MEM_CKPT") == "1":
            return orig_save_ckpt(self, local_path, *args, **kwargs)
        _trim_host_memory(empty_cuda=True)
        prev_mgr = getattr(_CKPT_SAVE_TLS, "active_manager", None)
        _CKPT_SAVE_TLS.active_manager = self
        try:
            return orig_save_ckpt(self, local_path, *args, **kwargs)
        finally:
            _CKPT_SAVE_TLS.active_manager = prev_mgr
            _trim_host_memory(empty_cuda=False)

    module.ShardedStateDictConfig = _mve_sharded_state_dict_cfg
    cls.save_checkpoint = _mve_low_mem_save_checkpoint
    cls._mve_low_mem_ckpt_patched = True


def install_optional_verifier_sdk_fallback():
    """Allow veRL's unused verifier to import, preferring any installed SDK."""
    with _LOCK:
        if sys.meta_path[-1:] != [_OPTIONAL_VERIFIER_SDK_FINDER]:
            if _OPTIONAL_VERIFIER_SDK_FINDER in sys.meta_path:
                sys.meta_path.remove(_OPTIONAL_VERIFIER_SDK_FINDER)
            sys.meta_path.append(_OPTIONAL_VERIFIER_SDK_FINDER)


def setup_worker_hook():
    """Defer heavy imports until veRL loads after Ray assigns worker devices."""
    receipt_p = os.environ.get("MVE_RAY_RUNTIME_RECEIPT", "").strip()
    if receipt_p:
        tok = os.environ.get("MVE_RAY_RUNTIME_TOKEN", "")
        safe_tok = "".join(ch for ch in tok if ch.isalnum() or ch in "-_")
        line = f'{{"token":"{safe_tok}","pid":{os.getpid()}}}\n'.encode("utf-8")
        try:
            fd = os.open(receipt_p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        except OSError:
            pass
    install_optional_verifier_sdk_fallback()
    with _LOCK:
        if _FINDER not in sys.meta_path:
            sys.meta_path.insert(0, _FINDER)
        activated = _ACTIVATED
    if not activated:
        _install_cached_wrappers()
    else:
        for mname in _FSDP_CKPT_MODULES:
            mod = sys.modules.get(mname)
            ns = _module_namespace(mod) if mod is not None else None
            if mod is not None and ns is not None and not _is_pending_module(mod, ns):
                patch_fsdp_checkpoint_manager(mod)

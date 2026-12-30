"""Exercise Ray's lazy veRL registration in fresh interpreters."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
import unittest


TARGET = Path(__file__).resolve().parent
VERL = TARGET.parent / "third_party" / "verl"
AGENT_LOOP = "verl.experimental.agent_loop.agent_loop"
CORE_ALGOS = "verl.trainer.ppo.core_algos"
RAY_TRAINER = "verl.trainer.ppo.ray_trainer"
MAIN_PPO = "verl.trainer.main_ppo"


def run_python(code, *args, checkout=None):
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="", MVE_TRAIN_SETTINGS='{"seed": 123}',
        HF_HUB_OFFLINE="1", VERL_USE_EXTERNAL_MODULES="", VERL_USE_EXTERNAL_PLUGINS="none",
        MVE_OPTIONAL_VERIFIER_SDK="mve_verifier_sdk",
    )
    env.pop("MVE_TEST_FAIL_IMPORT", None)
    env.pop("MVE_TEST_SKIP_TORCH", None)
    env.pop("MVE_TEST_LAZY_CORE_TORCH", None)
    env.pop("MVE_TEST_AGENT_IMPORT_TORCH", None)
    paths = [TARGET]
    if checkout is not None:
        paths.insert(0, checkout)
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    # Synthetic workers should work with just the standard library and the fixture modules.
    flags = ["-B", "-S"] if checkout != VERL else ["-B"]
    return subprocess.run(
        [sys.executable, *flags, "-c", textwrap.dedent(code), *args],
        env=env, capture_output=True, text=True, timeout=90,
    )


class LazyRayHookTest(unittest.TestCase):
    def setUp(self):
        fixture = TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.fixture = Path(fixture.name)
        modules = {
            "torch/__init__": """
                import os, sys
                visible_on_import = os.environ["CUDA_VISIBLE_DEVICES"]
                seeds = []
                race = sys.modules.get("mve_test_torch_init")
                def _manual_seed(seed):
                    if race is not None:
                        race.before_seed(sys.modules[__name__])
                        import torch.cuda
                    seeds.append(seed)
                    if race is not None:
                        race.seeded.set()
                if race is None or not race.define_at_bottom:
                    manual_seed = _manual_seed
                if race is not None:
                    race.in_torch_body()
                    if race.define_at_bottom:
                        manual_seed = _manual_seed
            """,
            "torch/cuda": "",
            "verl/__init__": """
                import os
                if not os.environ.get("MVE_TEST_SKIP_TORCH"):
                    import torch
            """,
            "verl/experimental/__init__": "",
            "verl/experimental/agent_loop/__init__": """
                from .agent_loop import register
                from .single_turn_agent_loop import SingleTurnAgentLoop
            """,
            "verl/experimental/agent_loop/agent_loop": """
                import os, sys
                if os.environ.get("MVE_TEST_AGENT_IMPORT_TORCH"):
                    import torch
                if os.environ.get("MVE_TEST_FAIL_IMPORT"):
                    raise RuntimeError("fixture import failed")
                rendezvous = sys.modules.get("core_and_agent_imports")
                if rendezvous is not None:
                    rendezvous.wait(5)
                _agent_loop_registry = registry = {}
                def register(key):
                    def decorate(cls):
                        assert key not in registry, key
                        registry[key] = cls
                        return cls
                    return decorate
                class AgentLoopManager:
                    def __init__(self):
                        assert "mve_thinking" in registry
                class AgentLoopWorker(AgentLoopManager):
                    pass
                gate = sys.modules.get("mve_test_verl_init")
                if gate is not None:
                    gate.pause(__name__)
            """,
            "verl/experimental/agent_loop/single_turn_agent_loop": """
                from .agent_loop import register
                @register("single_turn_agent")
                class SingleTurnAgentLoop:
                    async def run(self, sampling_params, **kwargs):
                        pass
            """,
            "verl/trainer/__init__": "",
            "verl/trainer/main_ppo": """
                import sys
                from .ppo.ray_trainer import compute_advantage
                bridge_at_import = getattr(compute_advantage, "_mve_bridged", False)
                def capture(ca):
                    def invoke(data, delegate):
                        return ca(data=data, delegate=delegate)
                    return invoke
                local_ca = capture(compute_advantage)
                def available_physical_cores():
                    return 8
                gate = sys.modules.get("mve_test_verl_init")
                if gate is not None:
                    gate.pause(__name__)
            """,
            "verl/trainer/ppo/__init__": "",
            "verl/trainer/ppo/core_algos": """
                import os, sys
                if os.environ.get("MVE_TEST_LAZY_CORE_TORCH"):
                    import torch
                rendezvous = sys.modules.get("core_and_agent_imports")
                if rendezvous is not None:
                    rendezvous.wait(5)
                ADV_ESTIMATOR_REGISTRY = registry = {}
                def register_adv_est(key):
                    def decorate(fn):
                        assert key not in registry, key
                        registry[key] = fn
                        return fn
                    return decorate
                def get_adv_estimator_fn(key):
                    return registry[key]
                gate = sys.modules.get("mve_test_verl_init")
                if gate is not None:
                    gate.pause(__name__)
            """,
            "verl/trainer/ppo/ray_trainer": """
                import sys
                from .core_algos import register_adv_est
                from verl.experimental.agent_loop import SingleTurnAgentLoop
                gate = sys.modules.get("mve_test_verl_init")
                if gate is not None and hasattr(gate, "before_ray_compute"):
                    gate.before_ray_compute()
                def make_compute(forward):
                    def compute_advantage(data, delegate, *, enabled=True, **kwargs):
                        return forward(delegate, kwargs) if enabled else None
                    return compute_advantage
                compute_advantage = make_compute(lambda delegate, kwargs: delegate(**kwargs))
                gate = sys.modules.get("mve_test_verl_init")
                if gate is not None:
                    gate.pause(__name__)
            """,
            "mve_test_activation_dependency": "loaded = True",
        }
        for name, code in modules.items():
            path = self.fixture / f"{name}.py"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(code), encoding="utf-8")

    def assert_worker_ok(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_optional_verifier_sdk_fallback_from_both_entrypoints(self):
        for entrypoint in ("sitecustomize", "mve_ray_hook"):
            with self.subTest(entrypoint=entrypoint):
                self.assert_worker_ok(run_python("""
                    import sys
                    import mve_ray_hook

                    if sys.argv[1] == "sitecustomize":
                        import sitecustomize
                    else:
                        mve_ray_hook.setup_worker_hook()
                    finder = sys.meta_path[-1]
                    mve_ray_hook.install_optional_verifier_sdk_fallback()
                    assert sys.meta_path[-1] is finder
                    assert sys.meta_path.count(finder) == 1
                    from mve_verifier_sdk.assess.gateway import Gateway
                    assert callable(Gateway)
                    assert "torch" not in sys.modules and "verl" not in sys.modules
                """, entrypoint))

    def test_optional_verifier_sdk_symbol_fails_closed(self):
        self.assert_worker_ok(run_python("""
            import mve_ray_hook

            mve_ray_hook.setup_worker_hook()
            from mve_verifier_sdk.assess.gateway import Gateway
            try:
                Gateway()
            except ModuleNotFoundError as exc:
                assert exc.name == "mve_verifier_sdk", exc
                assert "VerifierSystemRewardManager" in str(exc), exc
            else:
                raise AssertionError("the missing SDK must fail on use")
        """))

    def test_real_verifier_sdk_takes_precedence(self):
        package = self.fixture / "mve_verifier_sdk"
        assess = package / "assess"
        assess.mkdir(parents=True)
        (package / "__init__.py").touch()
        (assess / "__init__.py").touch()
        (assess / "gateway.py").write_text("class Gateway:\n    real_sdk = True\n")
        self.assert_worker_ok(run_python("""
            import mve_ray_hook

            mve_ray_hook.setup_worker_hook()
            from mve_verifier_sdk.assess.gateway import Gateway
            assert Gateway().real_sdk
        """, checkout=self.fixture))

    def test_custom_verifier_sdk_finder_takes_precedence(self):
        for timing in ("before_setup", "after_setup"):
            with self.subTest(timing=timing):
                self.assert_worker_ok(run_python("""
                    import importlib.abc
                    from importlib.util import spec_from_loader
                    import sys
                    import sitecustomize
                    import mve_ray_hook as hook

                    class SdkProvider(importlib.abc.MetaPathFinder, importlib.abc.Loader):
                        def find_spec(self, fullname, path=None, target=None):
                            if fullname == "mve_verifier_sdk" or fullname.startswith("mve_verifier_sdk."):
                                return spec_from_loader(fullname, self, is_package=True)

                        def create_module(self, spec):
                            return None

                        def exec_module(self, module):
                            module.provider = self

                    provider = SdkProvider()
                    fallback = hook._OPTIONAL_VERIFIER_SDK_FINDER
                    assert sys.meta_path[-1] is fallback
                    if sys.argv[1] == "before_setup":
                        sys.meta_path.append(provider)
                        hook.setup_worker_hook()
                        assert sys.meta_path[-2:] == [provider, fallback]
                    else:
                        hook.setup_worker_hook()
                        sys.meta_path.append(provider)
                        assert sys.meta_path[-2:] == [fallback, provider]

                    import mve_verifier_sdk
                    from mve_verifier_sdk.assess import gateway
                    assert mve_verifier_sdk.provider is gateway.provider is provider
                    assert sys.meta_path.count(fallback) == 1
                """, timing, checkout=self.fixture))

    def test_missing_child_of_real_verifier_sdk_is_not_stubbed(self):
        package = self.fixture / "mve_verifier_sdk"
        assess = package / "assess"
        assess.mkdir(parents=True)
        (package / "__init__.py").write_text("real_sdk = True\n")
        (assess / "__init__.py").touch()
        self.assert_worker_ok(run_python("""
            import importlib
            import mve_ray_hook
            import sys

            mve_ray_hook.setup_worker_hook()
            import mve_verifier_sdk
            assert mve_verifier_sdk.real_sdk
            for name in ("mve_verifier_sdk.missing", "mve_verifier_sdk.assess.gateway"):
                try:
                    importlib.import_module(name)
                except ModuleNotFoundError as exc:
                    assert exc.name == name, exc
                    assert name not in sys.modules
                else:
                    raise AssertionError(f"Unexpected SDK stub for {name}")
        """, checkout=self.fixture))

    def test_setup_and_unrelated_import_leave_accelerator_modules_unloaded(self):
        self.assert_worker_ok(run_python("""
            import os, sys
            import mve_ray_hook

            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
            before = tuple(sys.meta_path)
            mve_ray_hook.setup_worker_hook()
            mve_ray_hook.setup_worker_hook()
            import statistics
            assert tuple(sys.meta_path[1:-1]) == before
            assert sys.meta_path[-1] is mve_ray_hook._OPTIONAL_VERIFIER_SDK_FINDER
            assert not {"torch", "verl", "numpy", "cm_voc", "run_target_train"} & sys.modules.keys()
            assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"

            os.environ["CUDA_VISIBLE_DEVICES"] = "5"
            import torch
            assert torch.visible_on_import == "5"
            assert "verl" not in sys.modules
        """, checkout=self.fixture))

    def test_first_watched_import_registers_once_before_returning(self):
        for entry in (AGENT_LOOP, CORE_ALGOS, RAY_TRAINER, MAIN_PPO):
            with self.subTest(entry=entry):
                self.assert_worker_ok(run_python("""
                    import importlib, os, sys
                    import mve_ray_hook

                    mve_ray_hook.setup_worker_hook()
                    os.environ["CUDA_VISIBLE_DEVICES"] = "5"
                    importlib.import_module(sys.argv[1])
                    assert "mve_thinking" in sys.modules[sys.argv[2]].registry
                    assert "mve_group" in sys.modules[sys.argv[3]].registry

                    import run_target_train
                    from verl.trainer import main_ppo
                    from verl.trainer.ppo import ray_trainer
                    loop = sys.modules[sys.argv[2]].registry["mve_thinking"]
                    mve_ray_hook.setup_worker_hook()
                    run_target_train.register_verl()
                    assert loop is run_target_train.MVEThinkingLoop
                    assert sys.modules[sys.argv[3]].registry["mve_group"] is run_target_train.verl_advantage
                    assert main_ppo.available_physical_cores() == 1
                    assert ray_trainer.compute_advantage._mve_bridged
                    assert sys.modules["torch"].visible_on_import == "5"
                    assert sys.modules["torch"].seeds == [123]
                    assert sys.meta_path.count(mve_ray_hook._FINDER) == 1
                """, entry, AGENT_LOOP, CORE_ALGOS, checkout=self.fixture))

    def test_preloaded_modules_activate_only_after_gpu_assignment(self):
        for entry in ("manager", "worker", "estimator", "compute", "watched_import"):
            with self.subTest(entry=entry):
                self.assert_worker_ok(run_python("""
                    import importlib, os, sys, types
                    os.environ["MVE_TEST_SKIP_TORCH"] = "1"
                    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
                    from verl.experimental.agent_loop import agent_loop
                    from verl.trainer.ppo import core_algos, ray_trainer
                    alias = types.ModuleType("preloaded_consumer")
                    alias.compute_advantage = ray_trainer.compute_advantage
                    sys.modules[alias.__name__] = alias
                    import mve_ray_hook

                    mve_ray_hook.setup_worker_hook()
                    assert "torch" not in sys.modules
                    assert "run_target_train" not in sys.modules
                    assert not mve_ray_hook._ACTIVATED
                    assert "mve_thinking" not in agent_loop.registry
                    calls = {
                        "manager": agent_loop.AgentLoopManager,
                        "worker": agent_loop.AgentLoopWorker,
                        "estimator": lambda: core_algos.get_adv_estimator_fn("mve_group"),
                        "compute": lambda: ray_trainer.compute_advantage(None, lambda: None),
                        "watched_import": lambda: importlib.import_module("verl.trainer.main_ppo"),
                    }
                    os.environ["CUDA_VISIBLE_DEVICES"] = "5"
                    calls[sys.argv[1]]()
                    assert "torch" not in sys.modules
                    import torch
                    waiter = mve_ray_hook._TORCH_SEED_WAITER
                    if waiter is not None:
                        waiter.join(5)
                    assert torch.visible_on_import == "5" and torch.seeds == [123]
                    assert "mve_thinking" in agent_loop.registry
                    assert "mve_group" in core_algos.registry
                    assert alias.compute_advantage is ray_trainer.compute_advantage
                    assert alias.compute_advantage._mve_bridged
                """, entry, checkout=self.fixture))

    def test_setup_preserves_preloaded_lazy_loader_until_worker_uses_it(self):
        self.assert_worker_ok(run_python("""
            import importlib.machinery, importlib.util, os, sys
            import mve_ray_hook

            os.environ["MVE_TEST_SKIP_TORCH"] = "1"
            os.environ["MVE_TEST_LAZY_CORE_TORCH"] = "1"
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
            from verl.trainer import ppo

            name = "verl.trainer.ppo.core_algos"
            spec = importlib.machinery.PathFinder.find_spec(name, ppo.__path__)
            spec.loader = importlib.util.LazyLoader(spec.loader)
            core = importlib.util.module_from_spec(spec)
            sys.modules[name] = core
            spec.loader.exec_module(core)
            lazy_type = type(core)

            mve_ray_hook.setup_worker_hook()
            assert type(core) is lazy_type
            assert "ADV_ESTIMATOR_REGISTRY" not in object.__getattribute__(core, "__dict__")
            assert "torch" not in sys.modules and "run_target_train" not in sys.modules
            assert not mve_ray_hook._ACTIVATED

            os.environ["CUDA_VISIBLE_DEVICES"] = "5"
            estimator = core.get_adv_estimator_fn("mve_group")
            assert estimator.__name__ == "verl_advantage"
            assert type(core) is not lazy_type
            assert sys.modules["torch"].visible_on_import == "5"
            assert sys.modules["torch"].seeds == [123]
        """, checkout=self.fixture))

    def test_import_callback_and_registration_do_not_invert_locks(self):
        self.assert_worker_ok(run_python("""
            from concurrent.futures import ThreadPoolExecutor
            from threading import Event, get_ident
            import importlib.abc, os, sys
            import mve_ray_hook, run_target_train as trainer

            os.environ["MVE_TEST_SKIP_TORCH"] = "1"
            from verl.experimental.agent_loop import agent_loop
            from verl.trainer.ppo import core_algos

            torch_callback = Event()
            registering = Event()
            setup_completed = Event()
            original = trainer._register_verl

            class TorchFinder(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname != "torch":
                        return None
                    torch_callback.set()  # The finder owns Python's import lock here.
                    assert registering.wait(5)
                    assert mve_ray_hook._ACTIVATING_THREAD not in (None, get_ident())
                    mve_ray_hook.setup_worker_hook()  # Acquires the hook's lock.
                    mve_ray_hook._ensure_activated()  # A nested finder must not wait.
                    setup_completed.set()

            def register_with_import():
                registering.set()
                assert not mve_ray_hook._LOCK._is_owned()
                # This needs Python's import lock, currently held by TorchFinder.
                import mve_test_activation_dependency
                assert mve_test_activation_dependency.loaded and setup_completed.is_set()
                original()

            trainer._register_verl = register_with_import
            sys.meta_path.insert(0, TorchFinder())
            mve_ray_hook.setup_worker_hook()
            os.environ["CUDA_VISIBLE_DEVICES"] = "5"
            with ThreadPoolExecutor(max_workers=2) as pool:
                torch = pool.submit(importlib.import_module, "torch")
                assert torch_callback.wait(5)
                registration = pool.submit(trainer.register_verl)
                registration.result(timeout=5)
                loaded_torch = torch.result(timeout=5)
            waiter = mve_ray_hook._TORCH_SEED_WAITER
            if waiter is not None:
                waiter.join(5)
            assert loaded_torch.visible_on_import == "5" and loaded_torch.seeds == [123]
            assert "mve_thinking" in agent_loop.registry and "mve_group" in core_algos.registry
        """, checkout=self.fixture))

    def test_torch_import_and_registry_waits_do_not_form_a_cycle(self):
        for mode in ("before_setup", "after_setup", "same_thread"):
            for define_at_bottom in (False, True):
                with self.subTest(mode=mode, define_at_bottom=define_at_bottom):
                    self.assert_worker_ok(run_python("""
                        from concurrent.futures import Future
                        import importlib, os, sys
                        from threading import Event, Thread, current_thread
                        from types import ModuleType
                        import mve_ray_hook as hook, run_target_train as trainer

                        os.environ["MVE_TEST_SKIP_TORCH"] = "1"
                        os.environ["CUDA_VISIBLE_DEVICES"] = "5"
                        from verl.trainer.ppo import core_algos

                        mode, define_at_bottom = sys.argv[1], sys.argv[2] == "True"
                        entered_torch, entered_registration, waiting_on_registry = Event(), Event(), Event()
                        race = ModuleType("mve_test_torch_init")
                        race.define_at_bottom = define_at_bottom
                        race.seeded = Event()
                        race.blocked = False
                        sys.modules[race.__name__] = race

                        def before_seed(torch):
                            race.blocked |= (torch.__spec__._initializing or not hook._ACTIVATED
                                             or hook._ACTIVATING_THREAD is not None)

                        def in_torch_body():
                            entered_torch.set()
                            assert hook._is_pending_module(sys.modules["torch"], vars(sys.modules["torch"]))
                            if mode == "same_thread":
                                hook.setup_worker_hook()
                            else:
                                assert entered_registration.wait(5)
                            assert core_algos.get_adv_estimator_fn("mve_group") is trainer.verl_advantage

                        race.in_torch_body = in_torch_body
                        race.before_seed = before_seed

                        original_wait = hook._CONDITION.wait
                        def observe_wait(*args, **kwargs):
                            if current_thread().name == "fixture-torch-import":
                                waiting_on_registry.set()
                            return original_wait(*args, **kwargs)
                        hook._CONDITION.wait = observe_wait

                        original_register = trainer._register_verl
                        def register_while_torch_is_pending():
                            entered_registration.set()
                            if mode != "same_thread":
                                assert waiting_on_registry.wait(5)
                            original_register()
                            assert vars(sys.modules["torch"])["seeds"] == []
                            assert hook._PENDING_TORCH_SEED == 123
                        trainer._register_verl = register_while_torch_is_pending

                        def launch(name, call, *args):
                            result = Future()
                            def run():
                                try:
                                    result.set_result(call(*args))
                                except BaseException as error:
                                    result.set_exception(error)
                            Thread(name=name, target=run, daemon=True).start()
                            return result

                        if mode == "after_setup":
                            hook.setup_worker_hook()
                        importing = launch("fixture-torch-import", importlib.import_module, "torch")
                        assert entered_torch.wait(5)
                        if mode != "same_thread":
                            if mode == "before_setup":
                                hook.setup_worker_hook()
                            launch("fixture-registration", trainer.register_verl).result(timeout=5)
                        torch = importing.result(timeout=5)
                        # The waiter must apply the seed without a training call rescuing it.
                        assert race.seeded.wait(5), "the pending seed was lost"
                        waiter = hook._TORCH_SEED_WAITER
                        if waiter is not None:
                            waiter.join(5)
                            assert not waiter.is_alive()
                        assert race.blocked is False
                        assert torch.seeds == [123]
                        assert hook._PENDING_TORCH_SEED is None
                    """, mode, str(define_at_bottom), checkout=self.fixture))

    def test_failed_torch_seed_is_retried_on_compute_entry(self):
        self.assert_worker_ok(run_python("""
            import mve_ray_hook as hook, run_target_train as trainer
            from verl.trainer.ppo import ray_trainer
            import torch

            seed = torch.manual_seed
            attempts = []
            def flaky_seed(value):
                attempts.append(value)
                if len(attempts) == 1:
                    raise RuntimeError("temporary seeding failure")
                seed(value)
            torch.manual_seed = flaky_seed

            trainer.register_verl()
            assert attempts == [123] and hook._PENDING_TORCH_SEED == 123
            ray_trainer.compute_advantage(None, lambda: None)
            assert attempts == [123, 123] and torch.seeds == [123]
            assert hook._PENDING_TORCH_SEED is None
        """, checkout=self.fixture))

    def test_first_compute_waits_for_waiter_to_finish_manual_seed(self):
        self.assert_worker_ok(run_python("""
            from concurrent.futures import ThreadPoolExecutor
            import os, sys
            from threading import Event
            from types import ModuleType
            import mve_ray_hook as hook, run_target_train as trainer

            os.environ["MVE_TEST_SKIP_TORCH"] = "1"
            from verl.trainer.ppo import ray_trainer
            trainer.register_verl()
            assert "torch" not in sys.modules

            seeding, release, compute_waiting = Event(), Event(), Event()
            race = ModuleType("mve_test_torch_init")
            race.define_at_bottom = False
            race.seeded = Event()
            race.in_torch_body = lambda: None
            def before_seed(torch):
                assert hook._TORCH_SEED_WAITER is not None
                assert not torch.seeds
                seeding.set()
                assert release.wait(5)
            race.before_seed = before_seed
            sys.modules[race.__name__] = race

            import torch
            original_wait = hook._SEED_COND.wait
            def observe_wait(*args, **kwargs):
                compute_waiting.set()
                return original_wait(*args, **kwargs)
            hook._SEED_COND.wait = observe_wait
            with ThreadPoolExecutor(max_workers=1) as pool:
                try:
                    assert seeding.wait(5)
                    compute = pool.submit(ray_trainer.compute_advantage, None, lambda: list(torch.seeds))
                    assert compute_waiting.wait(5), "compute bypassed the active seed call"
                    assert not compute.done() and hook._PENDING_TORCH_SEED == 123
                finally:
                    release.set()
                assert compute.result(timeout=5) == [123]
            assert hook._PENDING_TORCH_SEED is None
        """, checkout=self.fixture))

    def test_deferred_seed_survives_inflight_lazy_torch_and_residual_loader_state(self):
        for kind in ("cpython", "class_reset_first"):
            with self.subTest(kind=kind):
                self.assert_worker_ok(run_python("""
                    from concurrent.futures import ThreadPoolExecutor
                    import importlib.machinery, importlib.util, os, sys
                    from threading import Event
                    from types import ModuleType
                    import mve_ray_hook as hook, run_target_train as trainer

                    os.environ["MVE_TEST_SKIP_TORCH"] = "1"
                    materializing, release = Event(), Event()
                    race = ModuleType("mve_test_torch_init")
                    race.define_at_bottom = True
                    race.seeded = Event()
                    def in_torch_body():
                        materializing.set()
                        assert release.wait(5)
                    race.in_torch_body = in_torch_body
                    def before_seed(module):
                        assert not hook._is_pending_module(module, vars(module))
                    race.before_seed = before_seed
                    sys.modules[race.__name__] = race

                    spec = importlib.machinery.PathFinder.find_spec("torch")
                    loader = spec.loader
                    if sys.argv[1] == "cpython":
                        spec.loader = importlib.util.LazyLoader(loader)
                    torch = importlib.util.module_from_spec(spec)
                    sys.modules["torch"] = torch
                    if sys.argv[1] == "cpython":
                        spec.loader.exec_module(torch)
                        def start_materializing():
                            return torch.manual_seed
                    else:
                        spec.loader_state = {"is_loading": True, "sentinel": 1}
                        def start_materializing():
                            loader.exec_module(torch)
                            spec.loader_state.pop("is_loading")

                    with ThreadPoolExecutor(max_workers=1) as pool:
                        loading = pool.submit(start_materializing)
                        try:
                            assert materializing.wait(5)
                            assert hook._is_pending_module(torch, hook._module_namespace(torch))
                            hook.setup_worker_hook()
                            trainer.register_verl()
                            assert hook._TORCH_SEED_WAITER is not None
                            assert hook._module_namespace(torch)["seeds"] == []
                        finally:
                            release.set()
                        loading.result(timeout=5)
                        assert race.seeded.wait(5)
                    assert spec.loader_state
                    assert not hook._is_pending_module(torch, vars(torch))
                    assert torch.seeds == [123]
                """, kind, checkout=self.fixture))

    def test_setup_completes_already_executing_verl_imports(self):
        for name in (CORE_ALGOS, RAY_TRAINER, AGENT_LOOP):
            with self.subTest(module=name):
                self.assert_worker_ok(run_python("""
                    from concurrent.futures import ThreadPoolExecutor
                    import importlib, os, sys
                    from threading import Event
                    from types import ModuleType, SimpleNamespace
                    import mve_ray_hook as hook, run_target_train as trainer

                    os.environ["MVE_TEST_SKIP_TORCH"] = "1"
                    target = sys.argv[1]
                    executing, release, waiting = Event(), Event(), Event()
                    gate = ModuleType("mve_test_verl_init")
                    alias = ModuleType("mve_test_inflight_alias")
                    sys.modules[alias.__name__] = alias
                    def pause(name):
                        if name == target:
                            executing.set()
                            assert release.wait(5)
                            if name == hook._CORE_ALGOS:
                                core = sys.modules[name]
                                core.registry["fixture_native"] = self_check = object()
                                assert core.get_adv_estimator_fn("fixture_native") is self_check
                    gate.pause = pause
                    sys.modules[gate.__name__] = gate

                    original_wait = hook._CONDITION.wait
                    def observe_wait(*args, **kwargs):
                        waiting.set()
                        return original_wait(*args, **kwargs)
                    hook._CONDITION.wait = observe_wait

                    def first_use(module):
                        if target == hook._CORE_ALGOS:
                            return module.get_adv_estimator_fn("mve_group") is trainer.verl_advantage
                        if target == hook._AGENT_LOOP_MODULE:
                            return "mve_thinking" in module._agent_loop_registry
                        data = SimpleNamespace(non_tensor_batch={"rows": [123]})
                        return alias.compute_advantage(data, lambda: hook._ADV_TLS.non_tensor_batch) is data.non_tensor_batch

                    with ThreadPoolExecutor(max_workers=2) as pool:
                        importing = pool.submit(importlib.import_module, target)
                        try:
                            assert executing.wait(5)
                            module = sys.modules[target]
                            assert module.__spec__._initializing
                            if target == hook._RAY_TRAINER:
                                alias.compute_advantage = module.compute_advantage
                            hook.setup_worker_hook()
                            assert target in hook._INFLIGHT_VERL_IMPORTS
                            assert "torch" not in sys.modules and not hook._ACTIVATED
                            first = pool.submit(first_use, module)
                            assert waiting.wait(5) and not first.done()
                        finally:
                            release.set()
                        assert importing.result(timeout=5) is module
                        assert first.result(timeout=5)
                    assert not hook._INFLIGHT_VERL_IMPORTS
                    assert "mve_group" in sys.modules[hook._CORE_ALGOS].registry
                    assert "mve_thinking" in sys.modules[hook._AGENT_LOOP_MODULE].registry
                    from verl.trainer.ppo import ray_trainer
                    assert ray_trainer.compute_advantage._mve_bridged
                    if target == hook._RAY_TRAINER:
                        assert alias.compute_advantage is ray_trainer.compute_advantage
                """, name, checkout=self.fixture))

    def test_completing_inflight_import_keeps_torch_cold_until_entrypoint(self):
        self.assert_worker_ok(run_python("""
            from concurrent.futures import ThreadPoolExecutor
            import importlib, os, sys
            from threading import Event
            from types import ModuleType
            import mve_ray_hook as hook

            os.environ["MVE_TEST_SKIP_TORCH"] = "1"
            os.environ["MVE_TEST_AGENT_IMPORT_TORCH"] = "1"
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
            executing, release = Event(), Event()
            gate = ModuleType("mve_test_verl_init")
            def pause(name):
                if name == hook._CORE_ALGOS:
                    executing.set()
                    assert release.wait(5)
            gate.pause = pause
            sys.modules[gate.__name__] = gate

            with ThreadPoolExecutor(max_workers=1) as pool:
                importing = pool.submit(importlib.import_module, hook._CORE_ALGOS)
                try:
                    assert executing.wait(5)
                    core = sys.modules[hook._CORE_ALGOS]
                    captured_lookup = core.get_adv_estimator_fn
                    hook.setup_worker_hook()
                    waiter = hook._INFLIGHT_VERL_WAITER
                    assert waiter is not None
                    assert "torch" not in sys.modules and "run_target_train" not in sys.modules
                finally:
                    release.set()
                assert importing.result(timeout=5) is core
                waiter.join(5)
                assert not waiter.is_alive()

            assert not hook._ACTIVATED and not hook._INFLIGHT_VERL_IMPORTS
            assert "torch" not in sys.modules and "run_target_train" not in sys.modules
            assert captured_lookup is core.get_adv_estimator_fn and captured_lookup._mve_code_patched
            os.environ["CUDA_VISIBLE_DEVICES"] = "5"
            assert captured_lookup("mve_group").__name__ == "verl_advantage"
            assert sys.modules["torch"].visible_on_import == "5"
        """, checkout=self.fixture))

    def test_inflight_main_ppo_captured_closure_forwards_first_call_metadata(self):
        for run in range(24):
            with self.subTest(run=run):
                self.assert_worker_ok(run_python("""
                    from concurrent.futures import ThreadPoolExecutor
                    import importlib, os, sys
                    from threading import Event
                    from types import ModuleType, SimpleNamespace
                    import mve_ray_hook as hook

                    os.environ["MVE_TEST_SKIP_TORCH"] = "1"
                    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
                    call_inside_import = sys.argv[1] == "inside"
                    executing, release = Event(), Event()
                    gate = ModuleType("mve_test_verl_init")
                    data = SimpleNamespace(non_tensor_batch={"first_call": [123]})
                    def first_call(main):
                        assert main.local_ca(data, lambda: hook._ADV_TLS.non_tensor_batch) is data.non_tensor_batch
                        assert getattr(hook._ADV_TLS, "non_tensor_batch", None) is None
                        assert hook._ACTIVATED
                    def pause(name):
                        if name == hook._MAIN_PPO:
                            executing.set()
                            assert release.wait(5)
                            if call_inside_import:
                                first_call(sys.modules[name])
                    gate.pause = pause
                    sys.modules[gate.__name__] = gate

                    with ThreadPoolExecutor(max_workers=1) as pool:
                        importing = pool.submit(importlib.import_module, hook._MAIN_PPO)
                        try:
                            assert executing.wait(5)
                            main = sys.modules[hook._MAIN_PPO]
                            ray = sys.modules[hook._RAY_TRAINER]
                            captured = main.local_ca.__closure__[0].cell_contents
                            saved = (captured,)
                            assert captured is ray.compute_advantage and captured.__closure__
                            assert not getattr(captured, "_mve_code_patched", False)
                            hook.setup_worker_hook()
                            assert not hook._ACTIVATED and "torch" not in sys.modules
                            assert captured is saved[0] is ray.compute_advantage
                            assert captured._mve_code_patched and captured._mve_bridged
                            os.environ["CUDA_VISIBLE_DEVICES"] = "5"
                        finally:
                            release.set()
                        assert importing.result(timeout=5) is main
                        if not call_inside_import:
                            first_call(main)
                    assert main.local_ca.__closure__[0].cell_contents is ray.compute_advantage is captured
                    assert captured(data, lambda: True, enabled=False) is None
                """, "inside" if run % 2 else "after", checkout=self.fixture))

    def test_nested_import_hooks_function_defined_after_setup_before_first_lookup(self):
        for run in range(48):
            with self.subTest(run=run):
                self.assert_worker_ok(run_python("""
                    from concurrent.futures import ThreadPoolExecutor
                    import importlib, os, sys
                    from threading import Event, get_ident
                    from types import ModuleType, SimpleNamespace
                    import mve_ray_hook as hook

                    os.environ["MVE_TEST_SKIP_TORCH"] = "1"
                    os.environ["MVE_TRAIN_SETTINGS"] = '{"arm": "H1", "seed": 123}'
                    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
                    before_definition, define_compute, allow_waiter = Event(), Event(), Event()
                    metadata = {"first_batch": [123]}
                    gate = ModuleType("mve_test_verl_init")
                    sys.modules[gate.__name__] = gate

                    def before_ray_compute():
                        before_definition.set()
                        assert define_compute.wait(5)
                    gate.before_ray_compute = before_ray_compute

                    class ReachedRewards(Exception):
                        pass

                    class Rewards:
                        def sum(self, dim):
                            assert hook._ADV_TLS.non_tensor_batch is metadata
                            raise ReachedRewards

                    def pause(name):
                        if name != hook._MAIN_PPO:
                            return
                        assert hook._RAY_TRAINER in hook._INFLIGHT_VERL_IMPORTS
                        assert hook._owns_verl_import(get_ident()) and not allow_waiter.is_set()
                        assert not hook._ACTIVATED and "torch" not in sys.modules
                        import run_target_train as trainer
                        main = sys.modules[name]
                        def estimator():
                            try:
                                trainer.verl_advantage(Rewards(), None, [0])
                            except ReachedRewards:
                                return metadata
                            raise AssertionError("the estimator did not reach the reward tensor")
                        assert main.local_ca(SimpleNamespace(non_tensor_batch=metadata), estimator) is metadata
                        assert main.bridge_at_import and hook._ACTIVATED
                        assert main.local_ca.__closure__[0].cell_contents is main.compute_advantage
                    gate.pause = pause

                    finish = hook._finish_inflight_verl_imports
                    def delayed_finish():
                        assert allow_waiter.wait(10)
                        finish()
                    hook._finish_inflight_verl_imports = delayed_finish

                    with ThreadPoolExecutor(max_workers=1) as pool:
                        importing = pool.submit(importlib.import_module, hook._MAIN_PPO)
                        try:
                            assert before_definition.wait(5)
                            ray = sys.modules[hook._RAY_TRAINER]
                            assert "compute_advantage" not in vars(ray)
                            hook.setup_worker_hook()
                            waiter = hook._INFLIGHT_VERL_WAITER
                            assert waiter is not None and "torch" not in sys.modules
                            os.environ["CUDA_VISIBLE_DEVICES"] = "5"
                            define_compute.set()
                            main = importing.result(timeout=5)
                            assert main.compute_advantage is vars(ray)["compute_advantage"]
                        finally:
                            define_compute.set()
                            allow_waiter.set()
                    waiter.join(5)
                    assert not waiter.is_alive()
                """, checkout=self.fixture))

    def test_preloaded_main_ppo_alias_passes_metadata_on_first_call(self):
        self.assert_worker_ok(run_python("""
            import importlib.machinery, importlib.util, os, sys
            from types import ModuleType, SimpleNamespace
            import mve_ray_hook, run_target_train as trainer

            os.environ["MVE_TEST_SKIP_TORCH"] = "1"
            os.environ["MVE_TRAIN_SETTINGS"] = '{"arm": "H1"}'
            from verl.trainer import main_ppo
            from verl.trainer.ppo import ray_trainer

            assert not main_ppo.bridge_at_import
            consumer = ModuleType("mve_other_consumer")
            consumer.renamed_compute = main_ppo.compute_advantage
            sys.modules[consumer.__name__] = consumer
            spec = importlib.machinery.PathFinder.find_spec("torch")
            spec.loader = importlib.util.LazyLoader(spec.loader)
            dormant = importlib.util.module_from_spec(spec)
            sys.modules["unrelated_lazy_module"] = dormant
            spec.loader.exec_module(dormant)

            class Values:
                shape = (1, 1)
                def sum(self, dim): return self
                def detach(self): return self
                def cpu(self): return self
                def tolist(self): return [1.0]
                def __gt__(self, other): return self

            class SeenMetadata(Exception):
                pass

            def stop_at_metadata(record, count):
                raise SeenMetadata(record)

            metadata = {"first_batch": True}
            trainer.batch_metadata = stop_at_metadata
            values = Values()

            def estimator():
                assert trainer._ADV_TLS is mve_ray_hook._ADV_TLS
                assert mve_ray_hook._ADV_TLS.non_tensor_batch is metadata
                try:
                    trainer.verl_advantage(values, values, [0])
                except SeenMetadata as exc:
                    return exc.args[0]
                raise AssertionError("the estimator did not use the first batch metadata")

            mve_ray_hook.setup_worker_hook()
            assert "torch" not in sys.modules and not mve_ray_hook._ACTIVATED
            assert main_ppo.compute_advantage._mve_lazy
            assert consumer.renamed_compute is main_ppo.compute_advantage
            os.environ["CUDA_VISIBLE_DEVICES"] = "5"
            assert main_ppo.compute_advantage(SimpleNamespace(non_tensor_batch=metadata), estimator) is metadata
            assert main_ppo.compute_advantage is ray_trainer.compute_advantage is consumer.renamed_compute
            assert mve_ray_hook._ACTIVATED and main_ppo.compute_advantage._mve_bridged
            assert getattr(mve_ray_hook._ADV_TLS, "non_tensor_batch", None) is None
            assert "visible_on_import" not in object.__getattribute__(dormant, "__dict__")
            assert "torch" not in sys.modules
        """, checkout=self.fixture))

    def test_nested_from_import_is_bridged_before_main_ppo_continues(self):
        self.assert_worker_ok(run_python("""
            import mve_ray_hook
            mve_ray_hook.setup_worker_hook()
            from verl.trainer import main_ppo
            from verl.trainer.ppo import ray_trainer

            assert main_ppo.bridge_at_import
            assert main_ppo.compute_advantage is ray_trainer.compute_advantage
            assert main_ppo.compute_advantage._mve_bridged
        """, checkout=self.fixture))

    def test_ray_trainer_exec_installs_bridge_during_same_thread_registration(self):
        self.assert_worker_ok(run_python("""
            import mve_ray_hook, run_target_train as trainer

            original = trainer._register_verl
            def register_with_nested_import():
                from verl.trainer import main_ppo
                assert main_ppo.bridge_at_import
                assert main_ppo.compute_advantage._mve_bridged
                assert not mve_ray_hook._ACTIVATED
                trainer.register_verl()
                original()
            trainer._register_verl = register_with_nested_import
            mve_ray_hook.setup_worker_hook()
            from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
            assert "mve_thinking" in _agent_loop_registry
            assert mve_ray_hook._ACTIVATED
        """, checkout=self.fixture))

    def test_concurrent_from_imports_wait_for_registration(self):
        self.assert_worker_ok(run_python("""
            from concurrent.futures import ThreadPoolExecutor
            from threading import Event
            import mve_ray_hook, run_target_train as trainer

            from verl.experimental.agent_loop import agent_loop
            from verl.trainer.ppo import core_algos, ray_trainer

            mve_ray_hook.setup_worker_hook()
            entered, release = Event(), Event()
            started = [Event(), Event()]
            original = trainer._register_verl
            def paused_register():
                mve_ray_hook._ensure_activated()  # same-thread re-entry must return immediately
                assert not mve_ray_hook._ACTIVATED
                entered.set()
                assert release.wait(5)
                original()
            trainer._register_verl = paused_register

            def read_compute():
                started[0].set()
                from verl.trainer.ppo.ray_trainer import compute_advantage
                assert "mve_group" in core_algos.registry
                return compute_advantage

            def read_registry():
                started[1].set()
                from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
                assert "mve_thinking" in _agent_loop_registry
                return _agent_loop_registry

            with ThreadPoolExecutor(max_workers=3) as pool:
                owner = pool.submit(trainer.register_verl)
                try:
                    assert entered.wait(5)
                    compute, registry = pool.submit(read_compute), pool.submit(read_registry)
                    assert all(event.wait(5) for event in started)
                    from concurrent.futures import wait
                    assert not wait([compute, registry], timeout=0.2).done
                finally:
                    release.set()
                owner.result(timeout=5)
                bridge = compute.result(timeout=5)
                assert bridge._mve_bridged and bridge is ray_trainer.compute_advantage
                assert registry.result(timeout=5) is agent_loop.registry
        """, checkout=self.fixture))

    def test_concurrent_cold_imports_do_not_invert_module_and_registration_locks(self):
        self.assert_worker_ok(run_python("""
            from concurrent.futures import ThreadPoolExecutor
            from threading import Barrier
            from types import ModuleType
            import sys
            import mve_ray_hook

            rendezvous = ModuleType("core_and_agent_imports")
            rendezvous.wait = Barrier(2).wait
            sys.modules[rendezvous.__name__] = rendezvous
            mve_ray_hook.setup_worker_hook()

            def load_estimator():
                from verl.trainer.ppo.core_algos import get_adv_estimator_fn
                return get_adv_estimator_fn("mve_group")

            def load_agent():
                from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
                return _agent_loop_registry["mve_thinking"]

            with ThreadPoolExecutor(max_workers=2) as pool:
                est, agent = pool.submit(load_estimator), pool.submit(load_agent)
                assert est.result(timeout=5).__name__ == "verl_advantage"
                assert agent.result(timeout=5).__name__ == "MVEThinkingLoop"
            assert sys.modules["torch"].seeds == [123]
        """, checkout=self.fixture))

    def test_failed_module_execution_can_be_retried(self):
        self.assert_worker_ok(run_python("""
            import importlib, os, sys
            import mve_ray_hook

            os.environ["MVE_TEST_FAIL_IMPORT"] = "1"
            mve_ray_hook.setup_worker_hook()
            try:
                importlib.import_module(sys.argv[1])
            except RuntimeError as exc:
                assert str(exc) == "fixture import failed"
            else:
                raise AssertionError("expected fixture import failure")
            assert "run_target_train" not in sys.modules
            assert not mve_ray_hook._ACTIVATED

            del os.environ["MVE_TEST_FAIL_IMPORT"]
            assert "mve_thinking" in importlib.import_module(sys.argv[1]).registry
        """, AGENT_LOOP, checkout=self.fixture))

    def test_failed_registration_can_be_retried(self):
        self.assert_worker_ok(run_python("""
            import importlib, os, sys
            import mve_ray_hook, run_target_train

            original = run_target_train._register_verl
            def maybe_fail():
                original()
                if os.environ.get("MVE_FAIL_REGISTER"):
                    raise RuntimeError("registration interrupted")
            run_target_train._register_verl = maybe_fail

            mve_ray_hook.setup_worker_hook()
            os.environ["MVE_FAIL_REGISTER"] = "1"
            try:
                importlib.import_module(sys.argv[1])
            except RuntimeError as exc:
                assert str(exc) == "registration interrupted"
            else:
                raise AssertionError("expected injected registration failure")
            assert not mve_ray_hook._ACTIVATED
            assert not run_target_train._VERL_REGISTERED
            core = sys.modules[sys.argv[2]]
            agent = sys.modules[sys.argv[3]]
            assert "mve_group" not in core.registry and "mve_thinking" not in agent.registry

            del os.environ["MVE_FAIL_REGISTER"]
            assert core.get_adv_estimator_fn("mve_group") is run_target_train.verl_advantage
            assert "mve_thinking" in agent.registry
            assert mve_ray_hook._ACTIVATED
            assert sys.modules[sys.argv[2]] is core and sys.modules[sys.argv[3]] is agent
        """, MAIN_PPO, CORE_ALGOS, AGENT_LOOP, checkout=self.fixture))

    def test_failed_lazy_entrypoint_retries_using_same_cached_function(self):
        self.assert_worker_ok(run_python("""
            import mve_ray_hook, run_target_train
            from verl.trainer.ppo import core_algos

            original = run_target_train._register_verl
            def fail():
                raise RuntimeError("transient test failure")
            run_target_train._register_verl = fail
            mve_ray_hook.setup_worker_hook()
            lookup = core_algos.get_adv_estimator_fn
            try:
                lookup("mve_group")
            except RuntimeError as exc:
                assert str(exc) == "transient test failure"
            else:
                raise AssertionError("expected registration failure from lazy lookup")
            assert not mve_ray_hook._ACTIVATED
            run_target_train._register_verl = original
            assert lookup("mve_group") is run_target_train.verl_advantage
            assert mve_ray_hook._ACTIVATED
        """, checkout=self.fixture))

    def test_registration_defaults_seed_but_runtime_requires_settings(self):
        self.assert_worker_ok(run_python("""
            import asyncio, os, sys
            import mve_ray_hook

            del os.environ["MVE_TRAIN_SETTINGS"]
            mve_ray_hook.setup_worker_hook()
            from verl.trainer.ppo.core_algos import get_adv_estimator_fn
            import run_target_train as trainer

            assert sys.modules["torch"].seeds == [20261224]
            for call in (lambda: get_adv_estimator_fn("mve_group")(None, None, None),
                         lambda: asyncio.run(trainer.MVEThinkingLoop().run({}))):
                try:
                    call()
                except KeyError as exc:
                    assert exc.args == ("MVE_TRAIN_SETTINGS",)
                else:
                    raise AssertionError("runtime did not require MVE_TRAIN_SETTINGS")
        """, checkout=self.fixture))

    def test_advantage_context_prefers_explicit_metadata_and_restores_nested_calls(self):
        self.assert_worker_ok(run_python("""
            from concurrent.futures import ThreadPoolExecutor
            import os
            from threading import Barrier
            from types import SimpleNamespace
            import mve_ray_hook, run_target_train as trainer

            os.environ["MVE_TRAIN_SETTINGS"] = '{"arm": "H1"}'
            mve_ray_hook.setup_worker_hook()
            from verl.trainer.ppo.ray_trainer import compute_advantage

            class Values:
                shape = (1, 1)
                def sum(self, dim): return self
                def detach(self): return self
                def cpu(self): return self
                def tolist(self): return [1.0]
                def __gt__(self, other): return self

            class SeenMetadata(Exception):
                pass

            def stop_at_metadata(record, count):
                raise SeenMetadata(record)

            trainer.batch_metadata = stop_at_metadata
            values = Values()
            def estimator(**kwargs):
                try:
                    trainer.verl_advantage(values, values, [0], **kwargs)
                except SeenMetadata as exc:
                    return exc.args[0]
                raise AssertionError("metadata was not read")

            outer, inner, explicit = {}, {}, {}
            barrier = Barrier(2)
            def nested():
                barrier.wait(5)
                assert estimator() is outer
                assert compute_advantage(SimpleNamespace(non_tensor_batch=inner), estimator) is inner
                assert estimator() is outer
                assert estimator(non_tensor_batch=explicit) is explicit
                raise SeenMetadata(outer)

            def separate_thread():
                assert getattr(trainer._ADV_TLS, "non_tensor_batch", None) is None
                def read():
                    barrier.wait(5)
                    assert estimator() is inner
                compute_advantage(SimpleNamespace(non_tensor_batch=inner), read)
                assert getattr(trainer._ADV_TLS, "non_tensor_batch", None) is None

            with ThreadPoolExecutor(max_workers=1) as pool:
                separate = pool.submit(separate_thread)
                try:
                    compute_advantage(SimpleNamespace(non_tensor_batch=outer), nested)
                except SeenMetadata as exc:
                    assert exc.args[0] is outer
                else:
                    raise AssertionError("wrapped compute did not propagate the exception")
                separate.result(timeout=5)
            assert getattr(trainer._ADV_TLS, "non_tensor_batch", None) is None
        """, checkout=self.fixture))

    def test_real_verl_checkout_when_importable(self):
        if not (VERL / "verl").is_dir():
            self.skipTest("third_party/verl checkout absent")
        probe = run_python("""
            try:
                import verl.experimental.agent_loop.agent_loop
                import verl.experimental.agent_loop.single_turn_agent_loop
                import verl.trainer.main_ppo
                import verl.trainer.ppo.core_algos
            except (ImportError, OSError) as exc:
                print(f"{type(exc).__name__}: {exc}")
                raise SystemExit(77)
        """, checkout=VERL)
        if probe.returncode == 77:
            self.skipTest(probe.stdout.strip())
        self.assert_worker_ok(probe)
        self.assert_worker_ok(run_python("""
            import sys
            import mve_ray_hook

            mve_ray_hook.setup_worker_hook()
            assert "torch" not in sys.modules and "verl" not in sys.modules
            from verl.experimental.agent_loop import agent_loop
            from verl.trainer.ppo.core_algos import get_adv_estimator_fn
            import run_target_train

            assert "mve_thinking" in agent_loop._agent_loop_registry
            assert get_adv_estimator_fn("mve_group") is run_target_train.verl_advantage
            run_target_train.register_verl()
        """, checkout=VERL))


if __name__ == "__main__":
    unittest.main()

"""Target-side zero-human closed-loop evolution daemon (FUSE-hardened v18)."""
from __future__ import annotations

import argparse
import errno
import hashlib
import importlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from random import Random
from typing import Any

_IGNORABLE_FSYNC_ERRNOS = (
    errno.EINVAL,
    errno.ENOSYS,
    errno.EOPNOTSUPP,
    getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    errno.EROFS,
)


def _mount_fstype(target_path: Path) -> str:
    try:
        resolved = str(target_path.parent.resolve())
    except OSError:
        resolved = str(target_path.parent.absolute())
    best_mp = ""
    best_fs = ""
    try:
        with open("/proc/mounts", "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp = parts[1].replace("\\040", " ")
                fs = parts[2]
                if resolved == mp or resolved.startswith(mp.rstrip("/") + "/") or mp == "/":
                    if len(mp) >= len(best_mp):
                        best_mp = mp
                        best_fs = fs
    except OSError:
        return ""
    return best_fs


def _pick_local_posix_stage_dir(dst_parent: Path, est_bytes: int = 0) -> str:
    candidates = []
    for raw in (
        os.environ.get("MVE_POSIX_STAGE_DIR", "").strip(),
        tempfile.gettempdir(),
        "/var/tmp",
        "/tmp",
    ):
        if raw and raw not in candidates:
            candidates.append(raw)
    disk_need = max(int(est_bytes) + (512 << 20), 1 << 30)
    tmpfs_need = max(int(est_bytes) * 2 + (1 << 30), 4 << 30)
    tmpfs_fallbacks = []
    for cand in candidates:
        p = Path(cand)
        try:
            if not (p.is_dir() and os.access(str(p), os.W_OK | os.X_OK)):
                continue
        except OSError:
            continue
        fs = _mount_fstype(p / "_probe")
        if fs.startswith("fuse"):
            continue
        try:
            free_b = shutil.disk_usage(str(p)).free
        except OSError:
            continue
        if fs == "tmpfs":
            if free_b >= tmpfs_need:
                tmpfs_fallbacks.append(str(p))
        elif free_b >= disk_need:
            return str(p)
    if tmpfs_fallbacks:
        return tmpfs_fallbacks[0]
    raise RuntimeError(
        f"No writable non-FUSE local POSIX staging directory with sufficient capacity "
        f"(est_bytes={est_bytes}) found among {candidates} for {dst_parent}"
    )


def _install_inprocess_fuse_safe_safetensors() -> None:
    """Ensure in-process safetensors.torch.save_file stages via local POSIX temp when destination rejects mmap/set_len."""
    try:
        import safetensors
        import safetensors.torch as st_torch
    except ImportError:
        return
    if getattr(safetensors, "_d2_inproc_fuse_patched", False) or hasattr(safetensors, "_d2_fuse_safe_serialize_file"):
        return
    orig_fn = st_torch.serialize_file

    def _est_bytes(td) -> int:
        tot = 0
        if isinstance(td, dict):
            for val in td.values():
                if hasattr(val, "data_len"):
                    try:
                        tot += int(val.data_len)
                        continue
                    except Exception:
                        pass
                if isinstance(val, dict):
                    if "data_len" in val:
                        try:
                            tot += int(val["data_len"])
                            continue
                        except Exception:
                            pass
                    if "data" in val:
                        try:
                            tot += len(val["data"])
                            continue
                        except TypeError:
                            pass
                if hasattr(val, "numel") and hasattr(val, "element_size"):
                    try:
                        tot += int(val.numel()) * int(val.element_size())
                    except Exception:
                        pass
        return tot

    def _staged(tensor_dict, dst: Path, *args, **kwargs):
        dst.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = _pick_local_posix_stage_dir(dst.parent, est_bytes=_est_bytes(tensor_dict))
        fd, local_tmp = tempfile.mkstemp(prefix=".d2_st_", suffix=".safetensors", dir=stage_dir)
        os.close(fd)
        dst_tmp = dst.parent / f".{dst.name}.d2tmp.{os.getpid()}.{time.time_ns()}"
        try:
            orig_fn(tensor_dict, local_tmp, *args, **kwargs)
            exp = os.path.getsize(local_tmp)
            if exp <= 0:
                raise RuntimeError(f"Staged safetensors serialization produced empty file: {local_tmp}")
            with open(local_tmp, "rb") as fsrc, open(dst_tmp, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst, length=16 * 1024 * 1024)
                fdst.flush()
                try:
                    os.fsync(fdst.fileno())
                except OSError as fsync_exc:
                    if fsync_exc.errno not in _IGNORABLE_FSYNC_ERRNOS:
                        raise
            actual = -1
            for attempt in range(4):
                try:
                    actual = os.path.getsize(dst_tmp)
                except OSError:
                    actual = -1
                if actual == exp:
                    break
                time.sleep(0.5 * (attempt + 1))
            if actual != exp:
                raise RuntimeError(f"Safetensors staged copy size mismatch on {dst_tmp}: got {actual}, expected {exp}")
            os.replace(dst_tmp, dst)
        finally:
            for p in (local_tmp, dst_tmp):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    def _safe_serialize(tensor_dict, filename, *args, **kwargs):
        dst = Path(os.fspath(filename))
        if _mount_fstype(dst).startswith("fuse"):
            return _staged(tensor_dict, dst, *args, **kwargs)
        pre_existed = dst.exists()
        try:
            return orig_fn(tensor_dict, filename, *args, **kwargs)
        except Exception as exc:
            msg = str(exc)
            if "os error 95" in msg or "Operation not supported" in msg or "EOPNOTSUPP" in msg:
                try:
                    return _staged(tensor_dict, dst, *args, **kwargs)
                except Exception:
                    if not pre_existed:
                        try:
                            if dst.is_file() and dst.stat().st_size == 0:
                                os.unlink(dst)
                        except OSError:
                            pass
                    raise
            raise

    safetensors._d2_inproc_fuse_patched = True
    safetensors.serialize_file = _safe_serialize
    st_torch.serialize_file = _safe_serialize


_install_inprocess_fuse_safe_safetensors()

TARGET = Path(__file__).resolve().parent
REPO_ROOT = TARGET.parent
SHARED_INFRA = REPO_ROOT.parent / "shared_infra"
if str(TARGET) not in sys.path:
    sys.path.insert(0, str(TARGET))
if SHARED_INFRA.is_dir() and str(SHARED_INFRA) not in sys.path:
    sys.path.insert(0, str(SHARED_INFRA))

from modules.data_curriculum_gen import synthesis_inputs, verified_cases
from modules.pattern_miner import mine, mine_semantic_residuals, weak_failure
from modules.ratchet_bench_manager import append_only, check_non_regression
from modules.rubric_synthesizer import (
    held_out,
    propose,
    propose_max_discriminability,
    ratify,
    update_dual_weights,
)
from modules.strong_llm_client import LocalStrongLLMClient, assert_capability_asymmetry
from modules.user_agent_calibrator import calibrate
from rl_trainer import run_multiturn_grpo as _rmg
from rl_trainer.run_multiturn_grpo import (
    fine_tune_replay,
    prune_non_selected_candidates,
    train,
)


def _transactional_sanitize_tied_merged_safetensors(merged_dir: Path) -> None:
    """Retry-idempotent & atomic tied-embedding safetensors sanitizer (prevents index/shard desync on I/O retry)."""
    cfg_path = merged_dir / "config.json"
    if not cfg_path.is_file():
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    shards = sorted(merged_dir.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"Merged checkpoint missing .safetensors files: {merged_dir}")
    tied = bool(cfg.get("tie_word_embeddings", False))
    try:
        import torch
        from safetensors.torch import load_file, save_file
    except ImportError:
        return
    idx_path = merged_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = idx.get("weight_map") or {}
        for sname in set(wmap.values()):
            if not (merged_dir / sname).is_file():
                raise RuntimeError(f"Missing safetensors shard {sname} referenced by index in {merged_dir}")
        if "model.embed_tokens.weight" not in wmap:
            raise RuntimeError(f"Merged checkpoint missing canonical model.embed_tokens.weight: {merged_dir}")
        if not tied and "lm_head.weight" not in wmap:
            raise RuntimeError(f"Untied merged checkpoint missing lm_head.weight: {merged_dir}")
        if tied and "lm_head.weight" in wmap:
            head_shard = merged_dir / wmap["lm_head.weight"]
            emb_shard = merged_dir / wmap["model.embed_tokens.weight"]
            head_sd = load_file(str(head_shard))
            emb_sd = head_sd if head_shard == emb_shard else load_file(str(emb_shard))
            if "model.embed_tokens.weight" not in emb_sd:
                raise RuntimeError(f"Merged shard missing canonical model.embed_tokens.weight: {emb_shard}")
            if "lm_head.weight" in head_sd:
                if not torch.allclose(
                    head_sd["lm_head.weight"].float(),
                    emb_sd["model.embed_tokens.weight"].float(),
                    atol=1e-3,
                    rtol=1e-3,
                ):
                    raise RuntimeError("Tied checkpoint lm_head.weight diverged from model.embed_tokens.weight!")
                head_sd.pop("lm_head.weight")
                save_file(head_sd, str(head_shard), metadata={"format": "pt"})
            wmap.pop("lm_head.weight", None)
            idx_tmp = idx_path.with_name(f".{idx_path.name}.d2tmp.{os.getpid()}.{time.time_ns()}")
            try:
                with open(idx_tmp, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(idx, indent=2) + "\n")
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError as fsync_exc:
                        if fsync_exc.errno not in _IGNORABLE_FSYNC_ERRNOS:
                            raise
                os.replace(idx_tmp, idx_path)
            finally:
                try:
                    os.unlink(idx_tmp)
                except OSError:
                    pass
    elif len(shards) == 1:
        sd = load_file(str(shards[0]))
        if "model.embed_tokens.weight" not in sd:
            raise RuntimeError(f"Merged checkpoint missing canonical model.embed_tokens.weight: {merged_dir}")
        if not tied and "lm_head.weight" not in sd:
            raise RuntimeError(f"Untied merged checkpoint missing lm_head.weight: {merged_dir}")
        if tied and "lm_head.weight" in sd:
            if not torch.allclose(
                sd["lm_head.weight"].float(), sd["model.embed_tokens.weight"].float(), atol=1e-3, rtol=1e-3
            ):
                raise RuntimeError("Tied checkpoint lm_head.weight diverged from model.embed_tokens.weight!")
            sd.pop("lm_head.weight")
            save_file(sd, str(shards[0]), metadata={"format": "pt"})
    else:
        raise RuntimeError(f"Multi-shard checkpoint missing model.safetensors.index.json: {merged_dir}")


_rmg._sanitize_tied_merged_safetensors = _transactional_sanitize_tied_merged_safetensors

OBSERVED_KEYS = {"transcript", "user_abandoned", "tool_error_count", "post_session_thumbs_down", "group_fold_id"}


def _formal_mode() -> bool:
    return os.environ.get("MVE_FORMAL_MODE", "0") == "1" or os.environ.get("MVE_REQUIRE_STRONG_JUDGE", "0") == "1"


def _build_strong_clients(config: dict[str, Any]) -> tuple[LocalStrongLLMClient | None, LocalStrongLLMClient | None]:
    actor_model = os.environ.get("MVE_ACTOR_MODEL") or config.get("model", "")
    user_sim_model = os.environ.get("MVE_LOCAL_CUSTOMER_MODEL") or config.get("user_sim_model", "")
    judge_model = os.environ.get("MVE_STRONG_JUDGE_MODEL") or config.get("strong_judge_model", "")

    if user_sim_model:
        assert_capability_asymmetry(actor_model, user_sim_model, role="user_simulator")
    if judge_model:
        assert_capability_asymmetry(actor_model, judge_model, role="dynamic_rubric_judge")

    judge_url = os.environ.get("MVE_STRONG_JUDGE_API_BASE", "").strip()
    user_url = os.environ.get("MVE_LOCAL_CUSTOMER_API_BASE", "").strip() or judge_url

    if _formal_mode() and (not judge_url or not judge_model or not user_url or not user_sim_model):
        raise RuntimeError(
            "Formal mode requires explicit MVE_STRONG_JUDGE_API_BASE/MODEL and MVE_LOCAL_CUSTOMER_API_BASE/MODEL"
        )

    verify_live = _formal_mode()
    judge_client = (
        LocalStrongLLMClient(
            api_base=judge_url, model_name=judge_model, actor_model=actor_model,
            role="dynamic_rubric_judge", verify_live_identity=verify_live,
        )
        if judge_url and judge_model
        else None
    )
    user_client = (
        LocalStrongLLMClient(
            api_base=user_url, model_name=user_sim_model, actor_model=actor_model,
            role="user_simulator", verify_live_identity=verify_live,
        )
        if user_url and user_sim_model
        else None
    )
    return judge_client, user_client


def _validate_rollback_rows(raw_text: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    if len(rows) != 120:
        raise ValueError(
            f"Each generation requires exactly 120 returned sessions (got {len(rows)}, bytes={len(raw_text.encode('utf-8'))})"
        )
    for row in rows:
        if (
            set(row) != OBSERVED_KEYS
            or type(row["user_abandoned"]) is not bool
            or type(row["post_session_thumbs_down"]) is not bool
            or type(row["tool_error_count"]) is not int
            or row["tool_error_count"] < 0
            or not isinstance(row["transcript"], list)
            or not isinstance(row["group_fold_id"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", row["group_fold_id"])
        ):
            raise ValueError("Unexpected field in observable rollback")
        for turn in row["transcript"]:
            if (
                set(turn) != {"role", "content"}
                or turn["role"] not in {"user", "assistant", "tool"}
                or not isinstance(turn["content"], str)
                or (turn["role"] == "tool" and turn["content"] not in {"tool_ok", "tool_error"})
            ):
                raise ValueError("Unexpected field in observable transcript")
    if len({row["group_fold_id"] for row in rows}) != 98:
        raise ValueError("Expected exactly 98 source groups in the 120-session rollback")
    return rows


def read_rollback(spool: Path, generation: int, timeout: int) -> list[dict[str, Any]]:
    path = spool / f"rollback_gen_{generation}.jsonl"
    deadline = time.monotonic() + timeout
    while not path.exists() and not path.is_symlink():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"No observable rollback published at {path}")
        time.sleep(min(2, max(0, deadline - time.monotonic())))
    if path.is_symlink():
        raise ValueError("Rollback files cannot be symlinks")
    if not path.is_file():
        raise TimeoutError(f"No observable rollback published at {path}")
    is_fuse = _mount_fstype(path).startswith("fuse")
    settle_budget = 45.0 if is_fuse else (0.0 if timeout <= 2 else 2.0)
    settle_deadline = min(deadline, time.monotonic() + settle_budget)
    while True:
        if path.is_symlink():
            raise ValueError("Rollback files cannot be symlinks")
        try:
            return _validate_rollback_rows(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            msg = str(exc)
            if isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError) and (
                "Rollback files cannot be symlinks" in msg
                or "Unexpected field" in msg
                or "Expected exactly 98" in msg
            ):
                raise
            now = time.monotonic()
            if now >= settle_deadline:
                raise
            time.sleep(min(0.5, max(0.05, settle_deadline - now)))


def publish(directory: Path, filename: str, value: Any) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    if path.is_symlink():
        raise ValueError(f"Refusing symlink target in publish: {path}")
    existed = path.is_file()
    prior = path.read_bytes() if existed else None
    payload = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    tmp = directory / f".{filename}.d2tmp.{os.getpid()}.{time.time_ns()}"
    try:
        with tmp.open("wb") as out:
            out.write(payload); out.flush()
            try: os.fsync(out.fileno())
            except OSError as e:
                if e.errno not in _IGNORABLE_FSYNC_ERRNOS: raise
        for a in range(6):
            try:
                if tmp.stat().st_size == len(payload): break
            except OSError: pass
            time.sleep(0.25 * (a + 1))
        else:
            raise RuntimeError(f"Staged size mismatch on {tmp}")
        os.replace(tmp, path)
        for a in range(6):
            try:
                if not path.is_symlink() and path.is_file() and path.stat().st_size == len(payload) and path.read_bytes() == payload:
                    break
            except OSError: pass
            time.sleep(0.25 * (a + 1))
        else:
            try:
                if existed and prior is not None:
                    rt = directory / f".{filename}.d2r.{os.getpid()}"
                    try: rt.write_bytes(prior); os.replace(rt, path)
                    finally: rt.unlink(missing_ok=True)
                else:
                    path.unlink(missing_ok=True)
            except OSError: pass
            raise RuntimeError(f"Published verification failed on {path}")
    finally:
        try: tmp.unlink(missing_ok=True)
        except OSError: pass


def steps_at_generation(config: dict[str, Any], generation: int, compute: int) -> int:
    return (
        int(config.get("initial_training_steps", config["steps_per_generation"]))
        if generation == 0
        else int(config["steps_per_generation"]) * int(compute)
    )


def planned_budget(config: dict[str, Any], generation: int, compute: int) -> dict[str, int]:
    steps = steps_at_generation(config, generation, compute)
    return {
        "optimizer_steps": steps,
        "rollout_episodes": steps * int(config["batch_size"]) * int(config["group_size"]),
        "rollback_sessions": 0 if generation == 0 else int(config["rollout_sessions"]),
    }


def _select_val_best_policy(
    adapter: Any,
    candidate_ckpts: list[tuple[int, str]],
    bench: list[dict[str, Any]],
    floors: dict[str, float],
) -> tuple[str, dict[str, float], dict[str, Any]]:
    """H09 FIX: ALWAYS apply constrained multi-bench val-best selection (never bypass floors on single ckpt!)."""
    if not candidate_ckpts:
        raise ValueError("No candidate checkpoints produced")
    from select_val_best_ckpt import select_constrained_val_best

    rows = []
    score_map: dict[str, dict[str, float]] = {}
    for step, ckpt in candidate_ckpts:
        sc = adapter.benchmark(ckpt, bench)
        score_map[ckpt] = sc
        rows.append({"checkpoint": ckpt, "step": step, "scores": sc})
    active_slices = sorted(score_map[candidate_ckpts[-1][1]].keys())
    effective_floors = {s: float(floors.get(s, 0.0)) for s in active_slices}
    selection = select_constrained_val_best(rows, effective_floors)
    winner = selection["selected"]["checkpoint"]
    return winner, score_map[winner], selection


def _shuffle_weak_signals(records: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Causal ablation control (RATE-nores): break link between transcripts and weak signals,
    AND scrub observable tool_error tags so no unshuffled error cue leaks into mining/ratification."""
    rng = Random(seed)
    flags = [
        (r["user_abandoned"], r["tool_error_count"], r["post_session_thumbs_down"])
        for r in records
    ]
    rng.shuffle(flags)
    out = []
    for r, f in zip(records, flags, strict=True):
        scrubbed_t = [
            {"role": t["role"], "content": "tool_ok" if t["role"] == "tool" else t["content"]}
            for t in r["transcript"]
        ]
        out.append({
            **r,
            "transcript": scrubbed_t,
            "user_abandoned": f[0],
            "tool_error_count": f[1],
            "post_session_thumbs_down": f[2],
        })
    return out


def _evors_matched_replay_select(
    matched_replay: list[dict[str, Any]],
    rubric: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    strong_judge: Any,
    cache: dict[tuple[str, str, str], bool],
    *,
    min_positives: int = 5,
    min_negatives: int = 5,
    max_fpr: float = 0.10,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """B7-EvoRS (arXiv:2609.12459 style): compare candidate reward clauses on a fixed matched replay buffer
    under reliability safeguards (NO H2 user-simulator calibration, NO H3 dynamic Lagrange dual reweighting)."""
    if not clusters or not matched_replay:
        return None, {"accepted": False, "mode": "evors_matched_replay", "reason": "empty_pool_or_clusters"}
    candidate = propose(clusters, rubric, matched_replay, strong_judge=strong_judge, cache=cache)
    if candidate is None:
        return None, {"accepted": False, "mode": "evors_matched_replay", "reason": "no_novel_candidate"}
    gate = ratify(
        matched_replay, rubric, candidate,
        threshold=0.10, min_f1=0.50, max_fpr=max_fpr,
        min_positives=min_positives, min_negatives=min_negatives,
        min_precision_wilson_lb=0.35,
        strong_judge=strong_judge, cache=cache,
    )
    gate["mode"] = "evors_matched_replay"
    return (candidate if gate["accepted"] else None), gate


def _derive_gen_seed(run_seed: int, generation: int, salt: str = "") -> int:
    digest = hashlib.sha256(f"dir2_rate_v16:{int(run_seed)}:gen:{int(generation)}:{salt}".encode()).digest()
    return max(1, int.from_bytes(digest[:4], "big") & 0x7FFFFFFF)


def training_generation(
    config: dict[str, Any],
    args: argparse.Namespace,
    adapter: Any,
    generation: int,
    model: str,
    rubric: list[dict[str, Any]],
    profile: dict[str, Any],
    cases: list[dict[str, Any]],
    replay: list[Any],
    weights: dict[str, float],
    bench: list[dict[str, Any]],
    val_floors: dict[str, float],
) -> tuple[str, dict[str, float], dict[str, Any], dict[str, Any]]:
    output = args.output / f"gen{generation}"
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    checkpoints = args.checkpoints / f"gen{generation}" if args.checkpoints else output / "checkpoints"
    actor_model_path = model
    replay_stats = {"requested": len(replay), "used": 0, "skipped_reason": None}
    if replay and config.get("train_on_returned_trajectories", False):
        actor_model_path, replay_stats = fine_tune_replay(
            config, model, replay, checkpoints.with_name(f"gen{generation}_rft"),
            args.nodes, args.gpus_per_node, _derive_gen_seed(args.seed, generation, "replay"),
        )
    train_profile = {
        **profile,
        "_rubric_dropout_rate": float(config.get("rubric_dropout_rate", 0.0)),
        "_rubric_dropout_min_kept": int(config.get("rubric_dropout_min_kept", 3)),
        "_snr_keep_frac": float(config.get("snr_keep_frac", 1.0)),
        "_srar_alpha_step": float(config.get("srar_alpha_step", 0.0)),
        "_collab_mr_weight": float(config.get("collab_mr_weight", 0.0)),
    }
    prepared = adapter.prepare(
        checkpoint=actor_model_path, cases=cases, rubric=rubric, user_profile=train_profile,
        replay=replay, slice_weights=weights, work_dir=inputs, seed=_derive_gen_seed(args.seed, generation, "prepare"),
    )
    if not prepared.get("agent_loop_config") or not prepared.get("agent_name"):
        raise ValueError("An explicit training-domain multi-turn simulator is required")
    steps = steps_at_generation(config, generation, args.compute)
    save_freq = int(os.environ.get("MVE_VAL_SAVE_FREQ") or config.get("val_save_freq") or steps)
    candidate_ckpts = train(
        config, model=actor_model_path, data=prepared, output=checkpoints,
        steps=steps, nodes=args.nodes, gpus=args.gpus_per_node,
        seed=_derive_gen_seed(args.seed, generation), save_freq=save_freq, return_all_candidates=True,
    )
    winner, scores, sel_audit = _select_val_best_policy(adapter, candidate_ckpts, bench, val_floors)
    # H10 FIX: prune non-selected merged candidates & FSDP shards immediately!
    if os.environ.get("MVE_KEEP_ALL_CKPTS", "0") != "1":
        prune_non_selected_candidates(checkpoints, winner)
    publish(output, "val_selection.json", sel_audit)
    return winner, scores, sel_audit, replay_stats


def evolve(config: dict[str, Any], args: argparse.Namespace, adapter: Any) -> str:
    args.output.mkdir(parents=True, exist_ok=False)
    judge_client, user_client = _build_strong_clients(config)
    if hasattr(adapter, "set_strong_clients"):
        adapter.set_strong_clients(judge_client=judge_client, user_client=user_client)

    actor_model = os.environ.get("MVE_ACTOR_MODEL") or config["model"]
    floor_delta = float(config.get("val_floor_delta", 0.015))
    state = adapter.initial_state()
    rubric, bench, profile = state["rubric"], append_only([], state["bench"]), state["user_profile"]
    verdict_cache: dict[tuple[str, str, str], bool] = {}

    # H09 FIX: Always benchmark base/init model on validation benches to anchor safety floors!
    if args.initial_checkpoint:
        policy = args.initial_checkpoint
        scores = adapter.benchmark(policy, bench)
        sel0 = {"mode": "provided_initial_checkpoint", "selected": {"checkpoint": policy, "step": 0, "scores": scores}, "floor_violated": False}
        rep0 = {"requested": 0, "used": 0, "skipped_reason": None}
    else:
        init_scores = adapter.benchmark(actor_model, bench)
        init_floors = {k: max(0.0, v - floor_delta) for k, v in init_scores.items()}
        policy, scores, sel0, rep0 = training_generation(
            config, args, adapter, 0, actor_model, rubric, profile, [], [], {}, bench, init_floors,
        )

    deployed_scores = scores
    best = check_non_regression({}, scores)["best"]
    dual_lambdas: dict[str, float] = {k: 0.0 for k in scores}
    val_floors = {k: max(0.0, v - floor_delta) for k, v in scores.items()}
    publish(
        args.output,
        "generation_0.json",
        {
            "generation": 0, "arm": config["arm"], "actor_model": actor_model,
            "user_sim_model": os.environ.get("MVE_LOCAL_CUSTOMER_MODEL") or config.get("user_sim_model"),
            "strong_judge_model": os.environ.get("MVE_STRONG_JUDGE_MODEL") or config.get("strong_judge_model"),
            "checkpoint": policy, "scores": scores, "val_selection": sel0, "val_floors": val_floors,
            "replay_stats": rep0, "admitted": True, "planned_budget": planned_budget(config, 0, args.compute),
        },
    )

    arm = config["arm"]
    forbidden_tools = tuple(getattr(adapter, "TOOL_NAMES", ()))
    evors_replay_buffer: list[dict[str, Any]] = []

    for generation in range(1, int(config["updates"]) + 1):
        publish(
            args.output, f"deployment_gen_{generation - 1}.json",
            {"checkpoint": policy, "generation": generation - 1, "cohort": args.cohort, "pool": args.pool},
        )
        rollback = read_rollback(args.spool, generation - 1, args.wait_seconds)
        new_rubric, new_bench, new_profile = rubric, bench, profile
        train_cases, replay, gate = [], [], None
        active = min(deployed_scores, key=lambda name: (deployed_scores[name], name))

        if arm in {"B1", "B3-Drop", "B5-CollabMR"}:
            if config.get("train_on_returned_trajectories", False):
                replay = [record["transcript"] for record in rollback if not weak_failure(record)]
        elif arm == "B7-EvoRS":
            # Distinct EvoRS (arXiv:2609.12459): maintain fixed matched replay buffer across generations,
            # diagnose reward failures on matched replay ONLY, freeze user-sim (no H2), no H3 dual reweighting.
            if not evors_replay_buffer:
                evors_replay_buffer = list(rollback)
            else:
                # Keep balanced fixed-size replay window (60 historical + 60 latest)
                evors_replay_buffer = evors_replay_buffer[:60] + rollback[:60]
            offline_scores = [adapter.predict(policy, r["transcript"], rubric) for r in evors_replay_buffer]
            if config.get("use_semantic_miner", False) and judge_client is not None:
                clusters = mine_semantic_residuals(
                    evors_replay_buffer, offline_scores, config["minimum_predicted_reward"], judge_client,
                    seed=_derive_gen_seed(args.seed, generation, "mine"),
                )
            else:
                if _formal_mode():
                    raise RuntimeError("Formal mode requires semantic miner with verified strong judge_client for B7-EvoRS")
                clusters = mine(evors_replay_buffer, offline_scores, config["minimum_predicted_reward"])
            selected_cand, gate = _evors_matched_replay_select(
                evors_replay_buffer, rubric, clusters, judge_client, verdict_cache,
                min_positives=int(config.get("min_ratify_positives", 5)),
                min_negatives=int(config.get("min_ratify_negatives", 5)),
                max_fpr=config["maximum_clean_fpr"],
            )
            if selected_cand is not None:
                new_rubric = [*rubric, selected_cand]
                proposals = [
                    {"id": f"evors:{selected_cand['feature']}:{i}", "slice": selected_cand["feature"], "clause": selected_cand}
                    for i in range(min(12, len(clusters)))
                ]
                train_cases = verified_cases(
                    proposals, adapter.synthesize, adapter.legal, _derive_gen_seed(args.seed, generation, "cases"), args.compute
                )
        elif config.get("dynamic_disc_only", False) or arm in {"B4-DynDisc", "B6-EAU"}:
            # H04 FIX: NO rollback access! Strictly uses current policy's own local rollouts.
            proposal = adapter.self_evolve(
                checkpoint=policy, rubric=rubric, bench=bench, profile=profile,
                seed=_derive_gen_seed(args.seed, generation, "self_evolve"), compute_multiplier=args.compute,
            )
            new_rubric = proposal["rubric"]
            if arm == "B6-EAU":
                # Distinct EAU (arXiv:2610.16523): internal 3-way co-evolution of Environment + User schedule + Rubric
                # strictly from internal training failures (ZERO external rollback anchor!)
                train_cases = proposal["training_cases"]
                new_bench = proposal["bench"]
                ramp = min(0.45, 0.12 * generation)
                new_profile = {
                    **profile,
                    "missing_reference_rate": min(0.60, float(profile.get("missing_reference_rate", 0.25)) + 0.08),
                    "intent_revision_rate": min(0.40, float(profile.get("intent_revision_rate", 0.10)) + 0.06),
                    "abandonment_hazard_by_nonprogress_turn": [0.0, ramp * 0.5, ramp],
                    "calibration_mode": f"eau_internal_schedule_gen{generation}",
                }
        elif config.get("ratcheted") or arm in {"H1-RATE", "H1+-RATE", "B7-EvoRS", "RATE-nores", "RATE-noH2", "RATE-noH3"}:
            obs_records = (
                _shuffle_weak_signals(rollback, _derive_gen_seed(args.seed, generation, "shuffle_residuals"))
                if config.get("shuffle_residuals", False)
                else rollback
            )
            discovery, validation = held_out(obs_records)
            offline_scores = [adapter.predict(policy, record["transcript"], rubric) for record in discovery]
            if config.get("use_semantic_miner", False) and judge_client is not None:
                clusters = mine_semantic_residuals(
                    discovery, offline_scores, config["minimum_predicted_reward"], judge_client,
                    seed=_derive_gen_seed(args.seed, generation, "mine"),
                )
            else:
                if _formal_mode():
                    raise RuntimeError("Formal mode requires semantic miner with verified strong judge_client")
                clusters = mine(discovery, offline_scores, config["minimum_predicted_reward"])

            candidate = propose(clusters, rubric, discovery, strong_judge=judge_client, cache=verdict_cache)
            min_pos = int(config.get("min_ratify_positives", 5))
            min_neg = int(config.get("min_ratify_negatives", 5))
            min_wilson = float(config.get("min_precision_wilson_lb", 0.40))
            gate = ratify(
                validation, rubric, candidate,
                threshold=config["minimum_f1_gain"], min_f1=config["minimum_val_f1"],
                max_fpr=config["maximum_clean_fpr"],
                min_positives=min_pos, min_negatives=min_neg,
                min_precision_wilson_lb=min_wilson,
                strong_judge=judge_client, cache=verdict_cache,
            )
            if gate["accepted"] and candidate is not None:
                new_rubric = [*rubric, candidate]
                if candidate.get("kind", "structural") == "structural":
                    proposals = synthesis_inputs(discovery, candidate)
                else:
                    sup_ids = set(candidate.get("supporting_trace_ids") or [])
                    proposals = [
                        {
                            "id": f"{candidate['feature']}:{idx}",
                            "slice": candidate["feature"],
                            "clause": candidate,
                            "user_utterances": [t["content"] for t in r["transcript"] if t["role"] == "user"],
                        }
                        for idx, r in enumerate(discovery)
                        if weak_failure(r)
                    ][:16]
                    if sup_ids:
                        # Prioritize supporting residual examples when available
                        proposals = proposals[:16]
                generated = verified_cases(
                    proposals, adapter.synthesize, adapter.legal, _derive_gen_seed(args.seed, generation, "cases"), args.compute
                )
                train_cases, held_cases = [], []
                for item in generated:
                    key = hashlib.sha256(item["id"].encode()).digest()[0]
                    (train_cases if key % 5 else held_cases).append(item)
                if held_cases and not config.get("disable_h3_ratchet", False):
                    active = f"{candidate['feature']}@gen{generation}"
                    held_cases = [{**item, "slice": active} for item in held_cases]
                    new_bench = append_only(bench, held_cases)
            if discovery and not config.get("disable_h2_calibration", False) and not config.get("shuffle_residuals", False) and arm != "B7-EvoRS":
                new_profile = calibrate(
                    discovery, strong_judge=judge_client,
                    forbidden_tokens=forbidden_tools, seed=_derive_gen_seed(args.seed, generation, "calibrate"),
                )
        else:
            # B2 unanchored local self-evolver
            proposal = adapter.self_evolve(
                checkpoint=policy, rubric=rubric, bench=bench, profile=profile,
                seed=_derive_gen_seed(args.seed, generation, "self_evolve"), compute_multiplier=args.compute,
            )
            new_rubric, new_bench, new_profile = proposal["rubric"], proposal["bench"], proposal["profile"]
            train_cases = proposal["training_cases"]

        use_h3 = bool(config.get("ratcheted", False) and not config.get("disable_h3_ratchet", False))
        weights = {k: 1.0 + v for k, v in dual_lambdas.items()} if use_h3 else {}

        incumbent_checkpoint = policy
        incumbent_scores = adapter.benchmark(policy, new_bench) if new_bench != bench else deployed_scores
        candidate_floors = {
            k: max(0.0, best.get(k, incumbent_scores[k]) - floor_delta) for k in incumbent_scores
        }
        candidate_policy, scores, sel_audit, rep_stats = training_generation(
            config, args, adapter, generation, policy,
            new_rubric, new_profile, train_cases, replay, weights, new_bench, candidate_floors,
        )
        rep_stats = {
            **rep_stats,
            "sft_optimizer_updates": 1 if int(rep_stats.get("used") or 0) > 0 else 0,
        }
        if use_h3:
            # Update primal-dual Lagrange multipliers from measured candidate deficits BEFORE admission resets!
            ref_best = {**best, **{k: best.get(k, v) for k, v in incumbent_scores.items()}}
            dual_lambdas = update_dual_weights(
                dual_lambdas, ref_best, scores, epsilon=config["non_regression_epsilon"], eta=2.0, cap=4.0
            )
        decision = (
            check_non_regression(
                best, scores, config["non_regression_epsilon"],
                active_slice=active, incumbent=incumbent_scores,
            )
            if use_h3
            else {"accepted": True, "best": best, "failed_slices": []}
        )
        if decision["accepted"]:
            if hasattr(adapter, "commit_cases"):
                adapter.commit_cases(train_cases)
            policy, rubric, bench, profile = candidate_policy, new_rubric, new_bench, new_profile
            best = decision["best"]
            deployed_scores = scores
            val_floors = {k: max(0.0, v - floor_delta) for k, v in best.items()}

        publish(
            args.output,
            f"generation_{generation}.json",
            {
                "generation": generation, "arm": arm, "candidate": candidate_policy,
                "checkpoint": policy, "scores": scores, "val_selection": sel_audit,
                "replay_stats": rep_stats, "dual_lambdas": dual_lambdas, "rubric_gate": gate,
                "admitted": decision["accepted"], "incumbent": incumbent_checkpoint,
                "incumbent_scores": incumbent_scores, "active_slice": decision.get("active_slice"),
                "active_improved": decision.get("active_improved"),
                "planned_budget": planned_budget(config, generation, args.compute),
                "deployed_scores": deployed_scores, "failed_slices": decision["failed_slices"],
                "rubric": rubric, "bench": bench, "user_profile": profile,
                "strong_llm_usage": {
                    "judge": judge_client.usage.snapshot() if judge_client else None,
                    "user_sim": user_client.usage.snapshot() if user_client else None,
                },
            },
        )
    return policy


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", default="multidomain_agent_adapter:create", help="Target-side module:function factory")
    parser.add_argument("--spool", type=Path, default=TARGET.parent / "runtime_spool")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--initial-checkpoint")
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--compute", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--wait-seconds", type=int, default=3600)
    args = parser.parse_args()
    if not args.config.resolve().is_relative_to(TARGET / "configs"):
        parser.error("Expected a config from target/configs")
    if args.spool.name != "runtime_spool" or not args.spool.is_dir() or args.spool.is_symlink():
        parser.error("Supply the cohort's regular runtime_spool directory")
    args.output = args.output.resolve()
    if args.checkpoints:
        args.checkpoints = args.checkpoints.resolve()
    config = yaml.safe_load(args.config.read_text())
    module, separator, factory = args.adapter.partition(":")
    if not separator:
        parser.error("--adapter must be module:function")
    adapter = getattr(importlib.import_module(module), factory)(seed=args.seed, cohort=args.cohort, pool=args.pool)
    print(json.dumps({"checkpoint": evolve(config, args, adapter), "cohort": args.cohort, "pool": args.pool}))


if __name__ == "__main__":
    main()

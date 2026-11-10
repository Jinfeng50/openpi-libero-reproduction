#!/usr/bin/env python3
"""Evaluate an openpi policy on LIBERO with optional latent-critic selection.

Run this from the simulator environment with LIBERO and ``openpi_client``.  The policy server remains unchanged;
only the client-side action-chunk execution strategy is varied.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import subprocess
import time
import logging
import math
import pathlib
import sys

import imageio
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy
import tqdm

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from openpi_libero_reproduction.transition_dataset import EpisodeTransitionRecorder  # noqa: E402
from openpi_libero_reproduction.benchmarks import (
    MAX_STEPS,
    load_initial_states,
    trial_count,
    task_metadata,
    select_tasks,
    summarize,
)

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--resize-size", type=int, default=224)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument(
        "--task-suite-name", choices=tuple(MAX_STEPS), default="libero_spatial"
    )
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--num-trials-per-task", type=int, default=None)
    parser.add_argument("--video-out-path", type=pathlib.Path, default=None)
    parser.add_argument(
        "--benchmark", choices=("libero", "libero_plus"), default="libero"
    )
    parser.add_argument("--task-ids", type=int, nargs="+", default=None)
    parser.add_argument(
        "--category", default=None, help="exact LIBERO-Plus perturbation category"
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "experiments" / time.strftime("eval_%Y%m%d_%H%M%S"),
    )
    parser.add_argument(
        "--checkpoint-id",
        default="unspecified",
        help="identifier of the server checkpoint",
    )
    parser.add_argument(
        "--save-videos", choices=("all", "failures", "none"), default="all"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--controller", choices=("baseline", "world_model"), default="baseline"
    )
    parser.add_argument(
        "--record-transitions",
        type=pathlib.Path,
        default=None,
        help="write one episode-level NPZ shard per rollout for world-model training",
    )
    parser.add_argument("--world-model-checkpoint", type=pathlib.Path, default=None)
    parser.add_argument("--world-model-device", default="cpu")
    parser.add_argument(
        "--world-model-encoder-weights", choices=("default", "none"), default="default"
    )
    parser.add_argument("--world-model-uncertainty-penalty", type=float, default=0.1)
    return parser.parse_args()


def eval_libero(args: argparse.Namespace) -> tuple[float, int]:
    from libero.libero import benchmark, get_libero_path

    np.random.seed(args.seed)
    args.num_trials_per_task = trial_count(args.benchmark, args.num_trials_per_task)
    if (
        args.replan_steps <= 0
        or args.num_trials_per_task <= 0
        or args.num_steps_wait < 0
    ):
        raise ValueError(
            "replan steps and trials must be positive; wait steps must be non-negative"
        )

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    classification = (
        pathlib.Path(benchmark.__file__).parent / "task_classification.json"
    )
    if (args.benchmark == "libero_plus") != classification.is_file():
        raise ValueError(
            "--benchmark does not match the imported LIBERO checkout; check LIBERO_DIR/PYTHONPATH"
        )
    metadata = (
        task_metadata(classification, args.task_suite_name)
        if args.benchmark == "libero_plus"
        else {}
    )
    if args.category and args.benchmark != "libero_plus":
        raise ValueError("--category requires LIBERO-Plus")
    tasks = [task_suite.get_task(i) for i in range(task_suite.n_tasks)]
    if args.benchmark == "libero_plus" and any(
        task.name not in metadata for task in tasks
    ):
        raise ValueError(
            "Plus classification does not cover this suite; check the upstream checkout"
        )
    task_ids = select_tasks(tasks, args.task_ids, metadata, args.category)
    max_steps = MAX_STEPS[args.task_suite_name]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outcomes_path = args.output_dir / "episodes.csv"
    if outcomes_path.exists():
        raise FileExistsError(
            f"Use a new output directory; refusing to overwrite {outcomes_path}"
        )
    video_dir = args.video_out_path or args.output_dir / "videos"
    if args.save_videos != "none":
        video_dir.mkdir(parents=True, exist_ok=True)

    def revision(directory):
        result = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    provenance = {
        "arguments": {
            key: str(value) if isinstance(value, pathlib.Path) else value
            for key, value in vars(args).items()
        },
        "repository_commit": revision(REPO_ROOT),
        "benchmark_commit": revision(pathlib.Path(benchmark.__file__).parents[3]),
        "benchmark_module": str(pathlib.Path(benchmark.__file__).resolve()),
        "bddl_root": get_libero_path("bddl_files"),
        "task_ids": task_ids,
        "suite_task_count": task_suite.n_tasks,
        "protocol": "first N initial states per task; task order index 0; client/environment seed only",
        "policy_rng": "server-owned; client seed does not reset server sampling",
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    rows = []
    fields = [
        "benchmark",
        "suite",
        "task_id",
        "task_name",
        "episode_idx",
        "seed",
        "controller",
        "category",
        "difficulty",
        "success",
        "steps",
    ]
    with outcomes_path.open("x", newline="") as handle:
        csv.DictWriter(handle, fieldnames=fields).writeheader()

    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    world_model_selector = None
    if args.controller == "world_model":
        from openpi_libero_reproduction.world_model_controller import (
            WorldModelActionSelector,
            align_action_chunk,
        )

        if args.world_model_checkpoint is None:
            raise ValueError(
                "--world-model-checkpoint is required with --controller world_model"
            )
        world_model_selector = WorldModelActionSelector(
            args.world_model_checkpoint,
            device=args.world_model_device,
            encoder_weights=args.world_model_encoder_weights,
            uncertainty_penalty=args.world_model_uncertainty_penalty,
        )

    total_episodes = 0
    total_successes = 0
    for task_id in tqdm.tqdm(task_ids, desc=args.task_suite_name):
        task = task_suite.get_task(task_id)
        initial_states = load_initial_states(task_suite, task_id)
        if args.num_trials_per_task > len(initial_states):
            raise ValueError(
                f"task {task_id} has only {len(initial_states)} initial states"
            )
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
        task_episodes = 0
        task_successes = 0
        try:
            for episode_idx in tqdm.tqdm(
                range(args.num_trials_per_task), desc=f"task {task_id}", leave=False
            ):
                env.reset()
                obs = env.set_init_state(initial_states[episode_idx])
                action_plan: collections.deque[np.ndarray] = collections.deque()
                chunks: list[tuple[int, np.ndarray]] = []
                recorder = (
                    EpisodeTransitionRecorder(
                        args.record_transitions,
                        suite=args.task_suite_name,
                        controller=args.controller,
                        task_id=task_id,
                        episode_idx=episode_idx,
                        prompt=str(task_description),
                        seed=args.seed,
                        replan_steps=args.replan_steps,
                    )
                    if args.record_transitions is not None
                    else None
                )
                pending_transition = None
                replay_images: list[np.ndarray] = []
                done = False
                t = 0
                while t < max_steps + args.num_steps_wait:
                    if t < args.num_steps_wait:
                        obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    img, wrist_img, state = _prepare_observation(obs, args.resize_size)
                    if args.save_videos != "none":
                        replay_images.append(img)

                    if not action_plan:
                        if pending_transition is not None:
                            _record_transition(
                                recorder,
                                pending_transition,
                                future_image=img,
                                future_wrist_image=wrist_img,
                                future_state=state,
                                future_step=t,
                                terminal_within_horizon=False,
                            )
                            pending_transition = None
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": state,
                            "prompt": str(task_description),
                        }
                        action_chunk = np.asarray(
                            client.infer(element)["actions"], dtype=np.float32
                        )
                        if (
                            action_chunk.ndim != 2
                            or len(action_chunk) < args.replan_steps
                        ):
                            raise ValueError(
                                f"policy returned {action_chunk.shape}; expected at least "
                                f"{args.replan_steps} actions"
                            )
                        if (
                            action_chunk.shape[1] != 7
                            or not np.isfinite(action_chunk).all()
                        ):
                            raise ValueError(
                                "policy actions must be finite with shape [horizon, 7]"
                            )
                        selected_actions = action_chunk[: args.replan_steps]
                        if world_model_selector is not None:
                            chunks.append((t, action_chunk.copy()))
                            chunks = [
                                (start, chunk)
                                for start, chunk in chunks
                                if start + len(chunk) >= t + args.replan_steps
                            ]
                            scoring_chunks = [
                                align_action_chunk(
                                    chunk,
                                    t - start,
                                    world_model_selector.action_horizon,
                                )
                                for start, chunk in chunks
                            ]
                            selected_index, _ = world_model_selector.select_chunk(
                                image=img,
                                wrist_image=wrist_img,
                                state=state,
                                prompt=str(task_description),
                                action_chunks=scoring_chunks,
                            )
                            start, chunk = chunks[selected_index]
                            selected_actions = chunk[
                                t - start : t - start + args.replan_steps
                            ]
                        pending_transition = {
                            "image": img.copy(),
                            "wrist_image": wrist_img.copy(),
                            "state": state.copy(),
                            "action_chunk": action_chunk.copy(),
                            "selected_actions": np.asarray(
                                selected_actions, dtype=np.float32
                            ).copy(),
                            "executed_steps": 0,
                            "start_step": t,
                        }
                        action_plan.extend(selected_actions)

                    obs, _, done, _ = env.step(action_plan.popleft().tolist())
                    if pending_transition is not None:
                        pending_transition["executed_steps"] += 1
                    if done:
                        if pending_transition is not None:
                            future_img, future_wrist_img, future_state = (
                                _prepare_observation(obs, args.resize_size)
                            )
                            _record_transition(
                                recorder,
                                pending_transition,
                                future_image=future_img,
                                future_wrist_image=future_wrist_img,
                                future_state=future_state,
                                future_step=t + 1,
                                terminal_within_horizon=True,
                            )
                            pending_transition = None
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                if pending_transition is not None:
                    future_img, future_wrist_img, future_state = _prepare_observation(
                        obs, args.resize_size
                    )
                    _record_transition(
                        recorder,
                        pending_transition,
                        future_image=future_img,
                        future_wrist_image=future_wrist_img,
                        future_state=future_state,
                        future_step=pending_transition["start_step"]
                        + pending_transition["executed_steps"],
                        terminal_within_horizon=False,
                    )
                if recorder is not None:
                    shard = recorder.finish(episode_success=done)
                    if shard is not None:
                        logging.info("Recorded transition shard: %s", shard)

                task_episodes += 1
                total_episodes += 1
                outcome = {
                    "benchmark": args.benchmark,
                    "suite": args.task_suite_name,
                    "task_id": task_id,
                    "task_name": task.name,
                    "episode_idx": episode_idx,
                    "seed": args.seed,
                    "controller": args.controller,
                    "category": metadata.get(task.name, {}).get("category", "original"),
                    "difficulty": metadata.get(task.name, {}).get("difficulty", ""),
                    "success": int(done),
                    "steps": t + int(done) - args.num_steps_wait,
                }
                rows.append(outcome)
                with outcomes_path.open("a", newline="") as handle:
                    csv.DictWriter(handle, fieldnames=fields).writerow(outcome)
                if args.save_videos == "all" or (
                    args.save_videos == "failures" and not done
                ):
                    suffix = "success" if done else "failure"
                    imageio.mimwrite(
                        video_dir
                        / f"task_{task_id:05d}_episode_{episode_idx:03d}_{suffix}.mp4",
                        replay_images,
                        fps=10,
                    )
                logging.info("Success: %s", done)
        finally:
            env.close()
        logging.info(
            "Task %s success rate: %.4f (%d/%d)",
            task_id,
            task_successes / task_episodes if task_episodes else 0.0,
            task_successes,
            task_episodes,
        )

    success_rate = total_successes / total_episodes if total_episodes else 0.0
    logging.info("Controller: %s", args.controller)
    logging.info("Total success rate: %.4f", success_rate)
    logging.info("Total episodes: %d", total_episodes)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summarize(rows), indent=2) + "\n"
    )
    return success_rate, total_episodes


def _get_libero_env(task, resolution: int, seed: int):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task_description = task.language
    task_bddl_file = (
        pathlib.Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )
    env = OffScreenRenderEnv(
        bddl_file_name=task_bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(seed)
    return env, task_description


def _prepare_observation(
    obs: dict, resize_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert simulator images/state to the exact policy input representation."""

    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(img, resize_size, resize_size)
    )
    wrist_img = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(wrist_img, resize_size, resize_size)
    )
    state = np.concatenate(
        (
            obs["robot0_eef_pos"],
            _quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32, copy=False)
    return img, wrist_img, state


def _record_transition(
    recorder: EpisodeTransitionRecorder | None,
    pending: dict,
    *,
    future_image: np.ndarray,
    future_wrist_image: np.ndarray,
    future_state: np.ndarray,
    future_step: int,
    terminal_within_horizon: bool,
) -> None:
    if recorder is None:
        return
    recorder.add(
        image=pending["image"],
        wrist_image=pending["wrist_image"],
        future_image=future_image,
        future_wrist_image=future_wrist_image,
        state=pending["state"],
        future_state=future_state,
        action_chunk=pending["action_chunk"],
        selected_actions=pending["selected_actions"],
        executed_steps=pending["executed_steps"],
        start_step=pending["start_step"],
        future_step=future_step,
        terminal_within_horizon=terminal_within_horizon,
    )


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float32).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = math.sqrt(max(0.0, 1.0 - float(quat[3] * quat[3])))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (quat[:3] * (2.0 * math.acos(float(quat[3])))) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    eval_libero(parse_args())

"""Showcase sidecar: plays model-vs-model games at watchable speed.

Usage:
    python -m keisei.showcase.runner --db-path path/to/db.sqlite \\
        [--cpu-threads 2] [--auto-showcase-interval 1800] [--no-auto-showcase]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import threading
import time
from typing import Any

import numpy as np

from keisei.db import _connect
from keisei.db.showcase import (
    MAX_SHOWCASE_QUEUE_DEPTH,
    claim_next_match,
    cleanup_orphaned_games,
    complete_queue_entry,
    create_showcase_game,
    mark_game_abandoned,
    mark_game_completed,
    queue_match,
    read_queue,
    write_heartbeat,
    write_showcase_move,
)
from keisei.showcase.heatmap import build_heatmap
from keisei.showcase.inference import (
    ModelCache,
    enforce_cpu_only,
    run_inference_with_evaluation,
)
from keisei.showcase.ownership import acquire_showcase_ownership
from keisei.training.model_registry import get_obs_channels

logger = logging.getLogger(__name__)

MAX_PLY = 512
SPEED_DELAYS = {"slow": 4.0, "normal": 2.0, "fast": 0.5}
HEARTBEAT_INTERVAL = 10.0
POLL_INTERVAL = 5.0
SAMPLING_TEMPERATURE = 0.5
SPEED_POLL_INTERVAL = 5  # re-read speed from DB every N plies (not every ply)


class ShowcaseRunner:
    """Main sidecar runner for showcase games."""

    def __init__(
        self,
        db_path: str,
        cpu_threads: int = 2,
        auto_showcase_interval: int = 1800,
        auto_showcase_enabled: bool = True,
    ) -> None:
        self.db_path = db_path
        self.cpu_threads = cpu_threads
        self.auto_showcase_interval = auto_showcase_interval
        self.auto_showcase_enabled = auto_showcase_enabled
        self.model_cache = ModelCache(max_size=2)
        self._stop_event = threading.Event()
        self._speed_event = threading.Event()
        self._last_auto_showcase = 0.0

    def _startup_cleanup(self) -> None:
        count = cleanup_orphaned_games(self.db_path)
        if count > 0:
            logger.info("Cleaned up %d orphaned showcase game(s)", count)

    def _write_heartbeat(self) -> None:
        write_heartbeat(self.db_path, pid=os.getpid())

    def _get_delay(self, speed: str) -> float:
        return SPEED_DELAYS.get(speed, 2.0)

    def _create_env(self) -> Any:
        from shogi_gym import SpectatorEnv
        return SpectatorEnv(max_ply=MAX_PLY, action_mode="spatial")

    def _load_models(self, match: dict[str, Any]) -> tuple[Any, Any, str, str, Any, Any]:
        """Load models and return (model_b, model_w, arch_b, arch_w, entry1, entry2)."""
        conn = _connect(self.db_path)
        try:
            e1 = conn.execute("SELECT * FROM league_entries WHERE id = ?", (match["entry_id_1"],)).fetchone()
            e2 = conn.execute("SELECT * FROM league_entries WHERE id = ?", (match["entry_id_2"],)).fetchone()
        finally:
            conn.close()

        if e1 is None or e2 is None:
            raise ValueError(f"League entry not found: {match['entry_id_1']} or {match['entry_id_2']}")

        def _load_entry(entry: Any) -> tuple[Any, str]:
            arch = entry["architecture"]
            params_raw = entry["model_params"]
            params = json.loads(params_raw) if isinstance(params_raw, str) else params_raw
            model = self.model_cache.get_or_load(str(entry["id"]), entry["checkpoint_path"], arch, params)
            return model, arch

        model_black, arch_black = _load_entry(e1)
        model_white, arch_white = _load_entry(e2)
        return model_black, model_white, arch_black, arch_white, e1, e2

    def _run_game(self, match: dict[str, Any]) -> None:
        """Play a single showcase game. Queue entry ALWAYS finalized via finally."""
        game_id: int | None = None
        try:
            try:
                model_black, model_white, arch_black, arch_white, e1, e2 = self._load_models(match)
            except (FileNotFoundError, ValueError) as e:
                logger.warning("Cannot start showcase game: %s", e)
                return

            game_id = create_showcase_game(
                self.db_path, queue_id=match["id"],
                entry_id_black=match["entry_id_1"], entry_id_white=match["entry_id_2"],
                elo_black=e1["elo_rating"], elo_white=e2["elo_rating"],
                name_black=e1["display_name"], name_white=e2["display_name"],
            )

            env = self._create_env()
            state = env.reset()
            logger.info("Showcase game %d started: %s vs %s", game_id,
                        e1["display_name"], e2["display_name"])

            ply = 0
            speed = match.get("speed", "normal")
            while not self._stop_event.is_set() and not env.is_over and ply < MAX_PLY:
                is_black_turn = state["current_player"] == "black"
                model = model_black if is_black_turn else model_white
                arch = arch_black if is_black_turn else arch_white

                observation_mode = "katago" if get_obs_channels(arch) == 50 else "default"
                obs = env.get_observation(observation_mode)
                start_ms = time.monotonic()
                policy_logits, win_prob, evaluation = run_inference_with_evaluation(
                    model, obs, arch, player=state["current_player"], position_ply=state["ply"],
                )
                inference_ms = int((time.monotonic() - start_ms) * 1000)

                # Keep the move names, probabilities and sampled move aligned to
                # one pre-step position, including on White's turn and for drops.
                legal_with_usi = env.legal_moves_with_usi()
                legal = [action_id for action_id, _ in legal_with_usi]
                legal_logits = policy_logits[legal].astype(np.float64, copy=False) / SAMPLING_TEMPERATURE
                legal_probs = np.exp(legal_logits - legal_logits.max())
                legal_probs /= legal_probs.sum()

                top_candidates = [
                    {
                        "action": legal_with_usi[idx][0],
                        "usi": legal_with_usi[idx][1],
                        "probability": round(float(legal_probs[idx]), 4),
                    }
                    for idx in np.argsort(legal_probs)[::-1][:3]
                    if legal_probs[idx] > 0.001
                ]

                chosen_idx = int(np.random.choice(len(legal), p=legal_probs))
                action, chosen_usi_real = legal_with_usi[chosen_idx]

                state = env.step(action)
                ply = state["ply"]

                if state["move_history"]:
                    usi_notation = state["move_history"][-1]["notation"]
                else:
                    usi_notation = f"action_{action}"

                heatmap = build_heatmap(
                    chosen_usi=chosen_usi_real,
                    legal_with_usi=legal_with_usi,
                    probs=dict(zip(legal, legal_probs, strict=True)),
                )

                write_showcase_move(
                    self.db_path, game_id=game_id, ply=ply, action_index=action,
                    usi_notation=usi_notation, board_json=json.dumps(state["board"]),
                    hands_json=json.dumps(state["hands"]), current_player=state["current_player"],
                    in_check=state.get("in_check", False), value_estimate=win_prob,
                    top_candidates=json.dumps(top_candidates), move_time_ms=inference_ms,
                    move_heatmap_json=json.dumps(heatmap),
                    move_usi=chosen_usi_real,
                    evaluation_json=json.dumps(evaluation, allow_nan=False),
                )

                # Re-read speed from DB periodically (not every ply — W10)
                if ply % SPEED_POLL_INTERVAL == 0:
                    try:
                        conn = _connect(self.db_path)
                        try:
                            row = conn.execute("SELECT speed FROM showcase_queue WHERE id = ?", (match["id"],)).fetchone()
                            speed = row["speed"] if row else speed
                        finally:
                            conn.close()
                    except Exception:
                        pass  # keep current speed

                delay = self._get_delay(speed)
                self._speed_event.wait(timeout=delay)
                self._speed_event.clear()

            if self._stop_event.is_set():
                mark_game_abandoned(self.db_path, game_id, "shutdown")
                logger.info("Showcase game %d abandoned (shutdown)", game_id)
            else:
                winner = state.get("winner")
                result = state.get("result", "in_progress")
                if winner in ("black", "white"):
                    status = f"{winner}_win"
                elif result in ("repetition", "impasse", "max_moves") or ply >= MAX_PLY:
                    status = "draw"
                else:
                    raise ValueError(f"Terminal game has no valid outcome: {result!r}")
                mark_game_completed(self.db_path, game_id, status, total_ply=ply)
                logger.info("Showcase game %d ended: %s (%d ply)", game_id, status, ply)

        except Exception:
            logger.exception("Showcase game failed (queue_id=%s, game_id=%s)", match["id"], game_id)
            if game_id is not None:
                try:
                    mark_game_abandoned(self.db_path, game_id, "error")
                except Exception:
                    logger.warning("Failed to abandon game %d during error recovery", game_id)

        finally:
            # S8: Use db_ops function with retry instead of raw SQL
            try:
                complete_queue_entry(self.db_path, match["id"])
            except Exception:
                logger.warning("Failed to finalize queue entry %s", match["id"])

    def _maybe_auto_showcase(self) -> None:
        if not self.auto_showcase_enabled:
            return
        if time.monotonic() - self._last_auto_showcase < self.auto_showcase_interval:
            return
        queue = read_queue(self.db_path)
        if queue:
            return
        conn = _connect(self.db_path)
        try:
            rows = conn.execute("SELECT id FROM league_entries WHERE status = 'active' ORDER BY elo_rating DESC LIMIT 2").fetchall()
        finally:
            conn.close()
        if len(rows) < 2:
            return
        queue_match(
            self.db_path, str(rows[0]["id"]), str(rows[1]["id"]), "normal",
            max_pending=MAX_SHOWCASE_QUEUE_DEPTH, validate_entries=True,
        )
        self._last_auto_showcase = time.monotonic()
        logger.info("Auto-showcase: queued top-2 league entries")

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(HEARTBEAT_INTERVAL):
            try:
                self._write_heartbeat()
            except Exception:
                logger.exception("Showcase heartbeat failed")

    def run(self) -> None:
        # Acquire before recovery or heartbeat writes; a second runner must not
        # alter the existing owner's live games or singleton heartbeat.
        with acquire_showcase_ownership(self.db_path):
            self._run_owned()

    def _run_owned(self) -> None:
        enforce_cpu_only(self.cpu_threads)
        self._startup_cleanup()
        self._write_heartbeat()
        heartbeat = threading.Thread(target=self._heartbeat_loop, name="showcase-heartbeat", daemon=True)
        heartbeat.start()
        logger.info("Showcase runner started (pid=%d, db=%s)", os.getpid(), self.db_path)
        try:
            while not self._stop_event.is_set():
                match = claim_next_match(self.db_path)
                if match is not None:
                    try:
                        self._run_game(match)
                    except Exception:
                        logger.exception("Unhandled error in _run_game (queue_id=%s)", match["id"])
                    continue
                try:
                    self._maybe_auto_showcase()
                except Exception:
                    logger.warning("Auto-showcase check failed", exc_info=True)
                self._stop_event.wait(timeout=POLL_INTERVAL)
        finally:
            self._stop_event.set()
            heartbeat.join()
            logger.info("Showcase runner stopped")

    def stop(self) -> None:
        self._stop_event.set()
        self._speed_event.set()


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    parser = argparse.ArgumentParser(description="Showcase sidecar runner")
    parser.add_argument("--db-path", required=True, help="Path to SQLite database")
    parser.add_argument("--cpu-threads", type=int, default=2, help="PyTorch CPU threads")
    parser.add_argument("--auto-showcase-interval", type=int, default=1800, help="Seconds between auto-showcase matches")
    parser.add_argument("--no-auto-showcase", action="store_true", help="Disable auto-showcase")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    runner = ShowcaseRunner(
        db_path=args.db_path, cpu_threads=args.cpu_threads,
        auto_showcase_interval=args.auto_showcase_interval,
        auto_showcase_enabled=not args.no_auto_showcase,
    )

    def handle_signal(signum: int, frame: Any) -> None:
        logger.info("Received signal %d, stopping...", signum)
        runner.stop()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    runner.run()


if __name__ == "__main__":
    main()

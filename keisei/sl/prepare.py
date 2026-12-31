"""SL data preparation: parse game records, replay positions, write shards."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np

from keisei.sl.dataset import OBS_SIZE, SCORE_NORMALIZATION, write_shard
from keisei.sl.parsers import CSAParser, GameFilter, GameParser, SFENParser

if TYPE_CHECKING:
    from shogi_gym import ReplayResult

logger = logging.getLogger(__name__)


def _build_parser_registry() -> dict[str, GameParser]:
    """Build a parser registry mapping file extensions to parser instances."""
    registry: dict[str, GameParser] = {}
    for parser_cls in [SFENParser, CSAParser]:
        parser = parser_cls()
        for ext in parser.supported_extensions():
            if ext in registry:
                raise ValueError(f"Duplicate parser for extension '{ext}'")
            registry[ext] = parser
    return registry


def _game_files(sources: list[str], parsers: dict[str, GameParser]) -> Iterator[Path]:
    for source in sources:
        path = Path(source)
        if path.is_dir():
            yield from sorted(p for p in path.iterdir() if p.suffix.lower() in parsers and p.is_file())
        elif path.is_file() and path.suffix.lower() in parsers:
            yield path
        else:
            logger.warning("Skipping missing or unsupported game source: %s", path)


def _write_game(directory: Path, game: ReplayResult, positions: int, shard_size: int) -> int:
    """Write only complete replays, with memory bounded by game rather than shard size."""
    obs = game.observations.reshape(-1, OBS_SIZE)
    scores = np.divide(game.material_balance, SCORE_NORMALIZATION, dtype=np.float32)
    offset = 0
    while offset < len(obs):
        shard, used = divmod(positions, shard_size)
        count = min(shard_size - used, len(obs) - offset)
        batch = slice(offset, offset + count)
        write_shard(
            directory / f"shard_{shard:03d}.bin",
            obs[batch],
            game.policy_targets[batch],
            game.value_targets[batch],
            scores[batch],
            append=used > 0,
        )
        positions += count
        offset += count
    return positions


def _publish(directory: Path, output: Path, metadata: dict[str, object]) -> None:
    """Keep the previous run intact until staging succeeds; fail closed during replacement."""
    manifest = directory / "shard_meta.json"
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    marker = directory / "incomplete.json"
    marker.write_text('{"incomplete": true}\n')
    marker.replace(output / manifest.name)
    for old in output.glob("shard_*.bin"):
        if not (directory / old.name).exists():
            old.unlink()
    for shard in directory.glob("shard_*.bin"):
        shard.replace(output / shard.name)
    manifest.replace(output / manifest.name)


def prepare_sl_data(
    game_sources: list[str],
    output_dir: str,
    min_ply: int = 40,
    min_rating: int | None = None,
    shard_size: int = 100_000,
    max_ply: int = 500,
) -> None:
    """Replay accepted records with the KataGo observation and spatial action encoders.

    ``max_ply`` sets the move-count feature scale, as in VecEnv. Unlike a live
    training environment, replay does not truncate longer expert records.
    """
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    if not 1 <= max_ply <= 65535:
        raise ValueError("max_ply must be between 1 and 65535")
    try:
        from shogi_gym import replay_game
    except ImportError as exc:
        raise RuntimeError(
            "SL preparation requires shogi_gym.replay_game. Build/install the native module "
            "from shogi-engine/crates/shogi-gym with maturin develop --release."
        ) from exc

    parsers = _build_parser_registry()
    game_filter = GameFilter(min_ply=min_ply, min_rating=min_rating)
    games = positions = filtered = parse_errors = replay_errors = 0
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".prepare-") as staging:
        directory = Path(staging)
        for path in _game_files(game_sources, parsers):
            parser = parsers[path.suffix.lower()]
            for number, record in enumerate(parser.parse_records(path), 1):
                if record is None:
                    parse_errors += 1
                    continue
                if not game_filter.accepts(record):
                    filtered += 1
                    continue
                try:
                    game = replay_game(
                        record.start_position,
                        [move.move_usi for move in record.moves],
                        record.outcome.value,
                        max_ply=max_ply,
                    )
                except ValueError as exc:
                    logger.warning("Skipping %s record %d during replay: %s", path, number, exc)
                    replay_errors += 1
                    continue
                positions = _write_game(directory, game, positions, shard_size)
                games += 1

        shards = (positions + shard_size - 1) // shard_size
        _publish(directory, output, {
            "placeholder": False,
            "num_shards": shards,
            "num_games": games,
            "num_positions": positions,
            "num_filtered": filtered,
            "parse_errors": parse_errors,
            "replay_errors": replay_errors,
            "observation_mode": "katago",
            "action_mode": "spatial",
            "max_ply": max_ply,
            "score_normalization": SCORE_NORMALIZATION,
        })
    logger.info(
        "Prepared %d positions in %d shards from %d games (%d filtered, %d parse errors, %d replay errors)",
        positions, shards, games, filtered, parse_errors, replay_errors,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="Prepare SL training data")
    parser.add_argument(
        "--sources",
        nargs="+",
        required=True,
        help="Directories or files containing game records",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for processed shards",
    )
    parser.add_argument("--min-ply", type=int, default=40)
    parser.add_argument("--min-rating", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=100_000)
    parser.add_argument("--max-ply", type=int, default=500, help="Match the PPO move-count feature scale")
    args = parser.parse_args()

    prepare_sl_data(
        game_sources=args.sources,
        output_dir=args.output,
        min_ply=args.min_ply,
        min_rating=args.min_rating,
        shard_size=args.shard_size,
        max_ply=args.max_ply,
    )


if __name__ == "__main__":
    main()

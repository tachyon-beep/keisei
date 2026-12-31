"""Memory-mapped SL dataset for training positions."""

from __future__ import annotations

import bisect
import json
import logging
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

# Per-position record layout in shard:
# observation: float32[50*81] = 16200 bytes
# policy_target: int64         = 8 bytes
# value_target: int64          = 8 bytes
# score_target: float32        = 4 bytes
# Total: 16220 bytes per position

logger = logging.getLogger(__name__)

OBS_SIZE = 50 * 81
OBS_BYTES = OBS_SIZE * 4  # float32
RECORD_SIZE = OBS_BYTES + 8 + 8 + 4  # 16220 bytes

# Score normalization divisor — shared between SL shard writer and RL buffer.
# Raw material difference in Shogi can range roughly -200 to +200. Dividing by
# this constant maps to ~[-1, 1] to prevent MSE score loss from dominating.
SCORE_NORMALIZATION = 76.0


# Structured dtype matching the shard binary layout exactly.
# Field order and sizes must match RECORD_SIZE and the SLDataset reader.
_SHARD_DTYPE = np.dtype([
    ("obs", np.float32, (OBS_SIZE,)),
    ("policy", np.int64),
    ("value", np.int64),
    ("score", np.float32),
])
assert _SHARD_DTYPE.itemsize == RECORD_SIZE  # verify layout matches


def write_shard(
    path: Path,
    observations: NDArray[np.float32],
    policy_targets: NDArray[np.int64],
    value_targets: NDArray[np.int64],
    score_targets: NDArray[np.float32],
    *,
    append: bool = False,
) -> None:
    """Write one batch of positions, optionally extending a staged shard."""
    if observations.ndim != 2 or observations.shape[1] != OBS_SIZE:
        raise ValueError(f"expected observations with shape (N, {OBS_SIZE}), got {observations.shape}")
    n = observations.shape[0]
    if any(target.shape != (n,) for target in (policy_targets, value_targets, score_targets)):
        raise ValueError(f"expected one policy, value and score target per position ({n},)")

    buf = np.empty(n, dtype=_SHARD_DTYPE)
    buf["obs"] = observations
    buf["policy"] = policy_targets
    buf["value"] = value_targets
    buf["score"] = score_targets
    with path.open("ab" if append else "wb") as file:
        buf.tofile(file)


class SLDataset(Dataset[dict[str, torch.Tensor]]):
    """Memory-mapped dataset reading from binary shard files."""

    def __init__(
        self,
        data_dir: Path,
        max_cache_size: int = 16,
    ) -> None:
        if max_cache_size < 1:
            raise ValueError(f"max_cache_size must be >= 1, got {max_cache_size}")

        meta_path = data_dir / "shard_meta.json"
        meta: dict[str, object] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_bytes())
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupt shard_meta.json at {meta_path}: {exc}"
                ) from exc
            if not isinstance(meta, dict):
                raise ValueError(f"Expected a JSON object in {meta_path}")
            if meta.get("placeholder"):
                raise ValueError(
                    f"Shard directory {data_dir} contains legacy placeholder data with all-zero observations. "
                    "Regenerate it with keisei-prepare-sl before training."
                )
            if meta.get("incomplete"):
                raise ValueError(f"Incomplete shard set in {data_dir}; rerun keisei-prepare-sl")

        self.data_dir = data_dir
        self.shards: list[tuple[Path, int]] = []
        self._cumulative: list[int] = []

        def _shard_sort_key(p: Path) -> int:
            m = re.search(r"shard_(\d+)\.bin$", p.name)
            return int(m.group(1)) if m else -1

        shard_files = sorted(data_dir.glob("shard_*.bin"), key=_shard_sort_key)
        total = 0
        for shard_path in shard_files:
            file_size = shard_path.stat().st_size
            remainder = file_size % RECORD_SIZE
            if remainder != 0:
                raise ValueError(
                    f"Corrupt shard {shard_path}: {remainder} trailing bytes after complete records"
                )
            n_positions = file_size // RECORD_SIZE
            if n_positions > 0:
                self.shards.append((shard_path, n_positions))
                total += n_positions
                self._cumulative.append(total)

        for key, actual in (("num_shards", len(self.shards)), ("num_positions", total)):
            if key in meta and meta[key] != actual:
                raise ValueError(f"{meta_path} declares {key}={meta[key]}, found {actual}")
        self._total = total
        self._mmap_cache: OrderedDict[Path, NDArray[np.uint8]] = OrderedDict()
        self._max_cache_size = max_cache_size

        if len(self.shards) > max_cache_size:
            logger.warning(
                "SLDataset has %d shards but max_cache_size=%d; "
                "consider increasing max_cache_size to reduce mmap re-opens",
                len(self.shards), max_cache_size,
            )

    def __len__(self) -> int:
        return self._total

    def _get_mmap(self, path: Path) -> NDArray[np.uint8]:
        if path in self._mmap_cache:
            self._mmap_cache.move_to_end(path)
            return self._mmap_cache[path]
        mmap = np.memmap(path, dtype=np.uint8, mode="r")
        self._mmap_cache[path] = mmap
        if len(self._mmap_cache) > self._max_cache_size:
            # Evict LRU entry. Safe because __getitem__ calls .copy() on all
            # np.frombuffer views — no caller retains a live view into the mmap.
            self._mmap_cache.popitem(last=False)
        return mmap

    def clear_cache(self) -> None:
        """Drop all cached mmap objects.

        Safe to call from worker_init_fn after fork. Not thread-safe —
        intended for single-threaded access per process (DataLoader worker model).
        """
        self._mmap_cache.clear()

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < 0 or idx >= self._total:
            raise IndexError(
                f"index {idx} out of range for dataset with {self._total} positions"
            )

        # Find which shard this index belongs to
        shard_idx = bisect.bisect_right(self._cumulative, idx)
        local_idx = idx - (self._cumulative[shard_idx - 1] if shard_idx > 0 else 0)

        shard_path, _ = self.shards[shard_idx]
        mmap = self._get_mmap(shard_path)

        offset = local_idx * RECORD_SIZE

        # Read observation
        obs_bytes = mmap[offset : offset + OBS_BYTES]
        obs = np.frombuffer(obs_bytes, dtype=np.float32).reshape(50, 9, 9).copy()

        # Read targets
        offset += OBS_BYTES
        policy = np.frombuffer(mmap[offset : offset + 8], dtype=np.int64).copy()
        offset += 8
        value = np.frombuffer(mmap[offset : offset + 8], dtype=np.int64).copy()
        offset += 8
        score = np.frombuffer(mmap[offset : offset + 4], dtype=np.float32).copy()

        policy_val = int(policy[0])
        value_val = int(value[0])

        if policy_val < 0 or policy_val >= 11259:
            raise ValueError(
                f"Invalid policy_target={policy_val} at index {idx} "
                f"(shard={shard_path.name}, local={local_idx}): "
                f"must be in [0, 11259)"
            )
        if value_val not in (0, 1, 2):
            raise ValueError(
                f"Invalid value_target={value_val} at index {idx} "
                f"(shard={shard_path.name}, local={local_idx}): "
                f"must be 0 (W), 1 (D), or 2 (L)"
            )

        return {
            "observation": torch.from_numpy(obs),
            "policy_target": torch.tensor(policy_val, dtype=torch.long),
            "value_target": torch.tensor(value_val, dtype=torch.long),
            "score_target": torch.tensor(score[0], dtype=torch.float32),
        }

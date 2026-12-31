"""Tests for the SL data preparation CLI."""

import json
import sys

import numpy as np
import pytest

from keisei.sl.dataset import RECORD_SIZE, SCORE_NORMALIZATION, SLDataset
from keisei.sl.prepare import prepare_sl_data


@pytest.fixture
def sample_sfen_dir(tmp_path):
    """Create a directory with a small SFEN game file."""
    sfen_content = (
        "result:win_black\n"
        "startpos\n"
        "7g7f\n"
        "3c3d\n"
        "2g2f\n"
        "8c8d\n"
    )
    sfen_file = tmp_path / "games" / "test.sfen"
    sfen_file.parent.mkdir()
    sfen_file.write_text(sfen_content)
    return tmp_path / "games"


def test_prepare_creates_shards(sample_sfen_dir, tmp_path):
    output_dir = tmp_path / "processed"
    prepare_sl_data(
        game_sources=[str(sample_sfen_dir)],
        output_dir=str(output_dir),
        min_ply=2,
    )
    dataset = SLDataset(output_dir)
    # 4 moves in the game -> 4 positions encoded
    assert len(dataset) == 4


def test_prepare_filters_short_games(tmp_path):
    # Game with only 1 move — should be filtered by min_ply=2
    sfen_content = "result:win_black\nstartpos\n7g7f\n"
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    (games_dir / "short.sfen").write_text(sfen_content)

    output_dir = tmp_path / "processed"
    prepare_sl_data(
        game_sources=[str(games_dir)],
        output_dir=str(output_dir),
        min_ply=2,
    )
    dataset = SLDataset(output_dir)
    assert len(dataset) == 0


def test_prepare_filters_by_min_rating(tmp_path):
    """Games with low rating metadata should be filtered out."""
    sfen_content = (
        "result:win_black\nrating:1200\n"
        "startpos\n7g7f\n3c3d\n"
    )
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    (games_dir / "low_rated.sfen").write_text(sfen_content)

    output_dir = tmp_path / "processed"
    prepare_sl_data(
        game_sources=[str(games_dir)],
        output_dir=str(output_dir),
        min_ply=1,
        min_rating=1500,
    )
    dataset = SLDataset(output_dir)
    assert len(dataset) == 0


def test_prepare_skips_corrupted_files(tmp_path):
    """Corrupted files should be skipped, other files still processed."""
    games_dir = tmp_path / "games"
    games_dir.mkdir()

    # Good game file
    good_content = "result:win_black\nstartpos\n7g7f\n3c3d\n"
    (games_dir / "good.sfen").write_text(good_content)

    # Corrupted file (binary garbage with .sfen extension)
    (games_dir / "bad.sfen").write_bytes(b"\x00\xff\xfe" * 100)

    output_dir = tmp_path / "processed"
    prepare_sl_data(
        game_sources=[str(games_dir)],
        output_dir=str(output_dir),
        min_ply=1,
    )
    dataset = SLDataset(output_dir)
    # Good file has 2 moves -> 2 positions; bad file skipped
    assert len(dataset) == 2


def test_prepare_handles_mixed_extensions(tmp_path):
    """Both .sfen and .csa files in the same directory should be processed."""
    games_dir = tmp_path / "games"
    games_dir.mkdir()

    sfen_content = "result:win_black\nstartpos\n7g7f\n3c3d\n"
    (games_dir / "game1.sfen").write_text(sfen_content)

    csa_content = (
        "V2.2\nN+A\nN-B\n"
        "P1-KY-KE-GI-KI-OU-KI-GI-KE-KY\n"
        "P2 * -HI *  *  *  *  * -KA * \n"
        "P3-FU-FU-FU-FU-FU-FU-FU-FU-FU\n"
        "P4 *  *  *  *  *  *  *  *  * \n"
        "P5 *  *  *  *  *  *  *  *  * \n"
        "P6 *  *  *  *  *  *  *  *  * \n"
        "P7+FU+FU+FU+FU+FU+FU+FU+FU+FU\n"
        "P8 * +KA *  *  *  *  * +HI * \n"
        "P9+KY+KE+GI+KI+OU+KI+GI+KE+KY\n"
        "+\n+7776FU\n-3334FU\n%TORYO\n"
    )
    (games_dir / "game2.csa").write_text(csa_content)

    output_dir = tmp_path / "processed"
    prepare_sl_data(
        game_sources=[str(games_dir)],
        output_dir=str(output_dir),
        min_ply=1,
    )
    dataset = SLDataset(output_dir)
    # SFEN: 2 moves -> 2 positions; CSA: 2 moves -> 2 positions
    assert len(dataset) == 4


class TestCSASourceIntegration:
    """HIGH-1: CSA file → shard end-to-end through prepare_sl_data()."""

    def _make_csa_game(self, games_dir):
        """Create a minimal CSA game file with 2 moves."""
        csa_content = (
            "V2.2\nN+PlayerA\nN-PlayerB\n"
            "P1-KY-KE-GI-KI-OU-KI-GI-KE-KY\n"
            "P2 * -HI *  *  *  *  * -KA * \n"
            "P3-FU-FU-FU-FU-FU-FU-FU-FU-FU\n"
            "P4 *  *  *  *  *  *  *  *  * \n"
            "P5 *  *  *  *  *  *  *  *  * \n"
            "P6 *  *  *  *  *  *  *  *  * \n"
            "P7+FU+FU+FU+FU+FU+FU+FU+FU+FU\n"
            "P8 * +KA *  *  *  *  * +HI * \n"
            "P9+KY+KE+GI+KI+OU+KI+GI+KE+KY\n"
            "+\n+7776FU\n-3334FU\n%TORYO\n"
        )
        (games_dir / "game.csa").write_text(csa_content)

    def test_csa_only_source_creates_shards(self, tmp_path):
        """CSA-only source directory should produce shards via prepare_sl_data()."""
        games_dir = tmp_path / "games"
        games_dir.mkdir()
        self._make_csa_game(games_dir)

        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
        )
        dataset = SLDataset(output_dir)
        # CSA game has 2 moves → 2 positions
        assert len(dataset) == 2

    def test_csa_value_encoding(self, tmp_path):
        """CSA game ending in %TORYO: side-to-move resigns, last_mover wins.

        In the test game: +7776FU, -3334FU, %TORYO
        After -3334FU, last_mover="-" (gote). %TORYO means side-to-move
        (sente, "+") resigns → last_mover (gote, "-") wins → WIN_WHITE.
        """
        games_dir = tmp_path / "games"
        games_dir.mkdir()
        self._make_csa_game(games_dir)

        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
        )
        dataset = SLDataset(output_dir)
        # WIN_WHITE: black-to-move positions get value_cat=2 (L)
        assert dataset[0]["value_target"].item() == 2
        # WIN_WHITE: white-to-move positions get value_cat=0 (W)
        assert dataset[1]["value_target"].item() == 0


class TestShardSizeBoundary:
    """The position cap applies within games and across game boundaries."""

    def test_multiple_games_trigger_shard_split(self, tmp_path):
        """Two 2-move games with shard_size=2: first game fills buffer → flush → second game → flush."""
        games_dir = tmp_path / "games"
        games_dir.mkdir()
        # Two separate game files, each with 2 moves
        (games_dir / "game1.sfen").write_text("result:win_black\nstartpos\n7g7f\n3c3d\n")
        (games_dir / "game2.sfen").write_text("result:win_white\nstartpos\n2g2f\n8c8d\n")

        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
            shard_size=2,
        )
        shard_files = sorted(output_dir.glob("shard_*.bin"))
        assert len(shard_files) == 2, f"Expected 2 shards, got {len(shard_files)}"

        dataset = SLDataset(output_dir)
        assert len(dataset) == 4

    def test_single_game_exceeding_shard_size(self, tmp_path):
        """A single game with 4 moves and shard_size=2 produces 2 shards (flush per position)."""
        games_dir = tmp_path / "games"
        games_dir.mkdir()
        sfen_content = "result:win_black\nstartpos\n7g7f\n3c3d\n2g2f\n8c8d\n"
        (games_dir / "game.sfen").write_text(sfen_content)

        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
            shard_size=2,
        )
        # Flush fires inside the per-move loop, so shard_size is a true cap.
        # 4 positions with shard_size=2 → 2 shards of 2 positions each.
        shard_files = sorted(output_dir.glob("shard_*.bin"))
        assert len(shard_files) == 2
        dataset = SLDataset(output_dir)
        assert len(dataset) == 4

    def test_remainder_flushed(self, tmp_path):
        """Positions that don't fill a shard should still be flushed at the end."""
        games_dir = tmp_path / "games"
        games_dir.mkdir()
        sfen_content = "result:win_black\nstartpos\n7g7f\n"
        (games_dir / "game.sfen").write_text(sfen_content)

        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
            shard_size=1000,  # much larger than our 1 position
        )
        shard_files = sorted(output_dir.glob("shard_*.bin"))
        assert len(shard_files) == 1, "Remainder should be flushed even if < shard_size"
        dataset = SLDataset(output_dir)
        assert len(dataset) == 1


class TestDeterministicFileOrdering:
    """Regression: Path.glob() order is filesystem-dependent; prepare_sl_data must sort."""

    def test_files_processed_in_sorted_order(self, tmp_path):
        """Two game files with distinct outcomes: shard positions must reflect sorted filename order."""
        games_dir = tmp_path / "games"
        games_dir.mkdir()

        # "aaa.sfen" → win_black, "zzz.sfen" → win_white
        # If sorted, aaa comes first → positions 0,1 are win_black (value 0,2)
        # then zzz → positions 2,3 are win_white (value 2,0)
        (games_dir / "zzz.sfen").write_text("result:win_white\nstartpos\n7g7f\n3c3d\n")
        (games_dir / "aaa.sfen").write_text("result:win_black\nstartpos\n2g2f\n8c8d\n")

        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
        )
        dataset = SLDataset(output_dir)
        assert len(dataset) == 4

        # Sorted order: aaa.sfen (win_black) first, then zzz.sfen (win_white)
        # aaa.sfen positions: move 0 (black-to-move, W=0), move 1 (white-to-move, L=2)
        assert dataset[0]["value_target"].item() == 0, "aaa.sfen pos 0: black wins, black-to-move → W(0)"
        assert dataset[1]["value_target"].item() == 2, "aaa.sfen pos 1: black wins, white-to-move → L(2)"
        # zzz.sfen positions: move 0 (black-to-move, L=2), move 1 (white-to-move, W=0)
        assert dataset[2]["value_target"].item() == 2, "zzz.sfen pos 0: white wins, black-to-move → L(2)"
        assert dataset[3]["value_target"].item() == 0, "zzz.sfen pos 1: white wins, white-to-move → W(0)"


class TestStaleShardsRemoved:
    """Regression: re-running prepare_sl_data must not leave stale shards from prior runs."""

    def test_fewer_shards_second_run_removes_stale(self, tmp_path):
        """If run 1 produces 2 shards and run 2 produces 1, stale shard_001 must be gone."""
        games_dir = tmp_path / "games"
        games_dir.mkdir()
        output_dir = tmp_path / "processed"

        # Run 1: 4 positions with shard_size=2 → 2 shards
        (games_dir / "game.sfen").write_text(
            "result:win_black\nstartpos\n7g7f\n3c3d\n2g2f\n8c8d\n"
        )
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
            shard_size=2,
        )
        assert len(list(output_dir.glob("shard_*.bin"))) == 2

        # Run 2: 1 position → 1 shard
        (games_dir / "game.sfen").write_text(
            "result:win_black\nstartpos\n7g7f\n"
        )
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
            shard_size=1000,
        )
        shard_files = list(output_dir.glob("shard_*.bin"))
        assert len(shard_files) == 1, (
            f"Stale shards from prior run remain: {[f.name for f in shard_files]}"
        )

        dataset = SLDataset(output_dir)
        assert len(dataset) == 1


class TestNonexistentSourcePath:
    """HIGH-1: prepare_sl_data with a non-existent source path."""

    def test_nonexistent_source_produces_zero_shards(self, tmp_path):
        """A source path that doesn't exist should produce zero shards, not crash."""
        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(tmp_path / "no_such_dir")],
            output_dir=str(output_dir),
            min_ply=1,
        )
        shard_files = list(output_dir.glob("shard_*.bin"))
        assert len(shard_files) == 0


def test_invalid_game_never_leaks_a_prefix_into_a_shard(tmp_path, caplog):
    source = tmp_path / "mixed.sfen"
    source.write_text(
        "result:win_black\nstartpos\n2g2f\n\n"
        "result:draw\nstartpos\n7g7f\n3c3d\n7f7d\n\n"
        "result:unknown\nstartpos\n7g7f\n\n"
        "result:win_black\n9/9/9/9/9/9/9/9/9 b - 1\n7g7f\n\n"
        "result:draw\nstartpos\n7g7f\n3c3d\n\n"
        "result:win_white\nrating:800\nstartpos\n2g2f\n"
    )
    output = tmp_path / "processed"
    prepare_sl_data([str(source)], str(output), min_ply=1, min_rating=1500, shard_size=2)
    dataset = SLDataset(output)
    assert [count for _, count in dataset.shards] == [2, 1]
    assert [dataset[i]["value_target"].item() for i in range(3)] == [0, 1, 1]
    # First and second accepted games start afresh and use distinct opening moves.
    np.testing.assert_array_equal(dataset[0]["observation"].numpy(), dataset[1]["observation"].numpy())
    assert dataset[0]["policy_target"].item() != dataset[1]["policy_target"].item()
    meta = json.loads((output / "shard_meta.json").read_text())
    assert (meta["num_games"], meta["num_positions"], meta["num_filtered"]) == (2, 3, 1)
    assert (meta["parse_errors"], meta["replay_errors"]) == (1, 2)
    assert "mixed.sfen record 2" in caplog.text
    assert "ply 3: illegal move 7f7d" in caplog.text


def test_bad_csa_records_do_not_silently_turn_into_other_legal_moves(tmp_path):
    source = tmp_path / "mixed.csa"
    records = [
        "PI,+,+7776HI,%TORYO",  # source is a pawn, not a rook
        "PI,+,+7776FU,+3334FU,%TORYO",  # wrong player
        "PI,+,+7776FU,garbage,-3334FU,%TORYO",
        "PI,+,+7776FU,%TORYO,-3334FU,%TORYO",
        "PI82KA,+,+7776FU,%TORYO",  # handicap removes the wrong piece
        "P1-KY-KE-GI-KI-OU-KI-GI-KE-KY,+,+7776FU,%TORYO",
        "P+59OU00FU,P-51OU,+,+0055TO,%TORYO",  # cannot drop a promoted pawn
        "PI,+,+7776FU,%CHUDAN",
        "PI,+,+7776FU,-3334FU,+7775FU,%TORYO",  # moving from a vacated square
        "PI,+,+7776FU,-3334FU,+7674FU,%TORYO",  # impossible pawn jump
        "PI,+,+7776FU,T1,-3334FU,T2,%TORYO",
    ]
    source.write_text("\n/\n".join(records))
    output = tmp_path / "processed"
    prepare_sl_data([str(source)], str(output), min_ply=1, shard_size=1)
    dataset = SLDataset(output)
    assert len(dataset) == 2
    assert [dataset[i]["value_target"].item() for i in range(2)] == [2, 0]
    meta = json.loads((output / "shard_meta.json").read_text())
    assert meta["num_games"] == 1
    assert meta["parse_errors"] + meta["replay_errors"] == len(records) - 1


def test_missing_native_module_preserves_the_last_valid_run(sample_sfen_dir, tmp_path, monkeypatch):
    output = tmp_path / "processed"
    prepare_sl_data([str(sample_sfen_dir)], str(output), min_ply=1)
    monkeypatch.setitem(sys.modules, "shogi_gym", None)
    with pytest.raises(RuntimeError, match="shogi_gym.replay_game"):
        prepare_sl_data([str(sample_sfen_dir)], str(output), min_ply=1)
    assert len(SLDataset(output)) == 4


def test_empty_rerun_removes_every_prior_shard(sample_sfen_dir, tmp_path):
    output = tmp_path / "processed"
    prepare_sl_data([str(sample_sfen_dir)], str(output), min_ply=1, shard_size=1)
    prepare_sl_data([str(sample_sfen_dir)], str(output), min_ply=5)
    assert len(SLDataset(output)) == 0
    meta = json.loads((output / "shard_meta.json").read_text())
    assert (meta["num_games"], meta["num_positions"], meta["num_shards"]) == (0, 0, 0)


@pytest.mark.parametrize("options", [{"shard_size": 0}, {"max_ply": 0}, {"max_ply": 65536}])
def test_invalid_parameters_do_not_publish_a_run(sample_sfen_dir, tmp_path, options):
    output = tmp_path / "processed"
    with pytest.raises(ValueError):
        prepare_sl_data([str(sample_sfen_dir)], str(output), min_ply=1, **options)
    assert not output.exists()


class TestParserRegistryDuplicateExtension:
    """M1: _build_parser_registry raises ValueError on duplicate extensions."""

    def test_duplicate_extension_raises_value_error(self):
        """Patching parser list to include a duplicate extension triggers ValueError."""
        from unittest.mock import patch

        from keisei.sl.parsers import SFENParser
        from keisei.sl.prepare import _build_parser_registry

        # Patch the parser class list so both entries are SFENParser,
        # which means ".sfen" will be registered twice.
        with patch(
            "keisei.sl.prepare.SFENParser", SFENParser
        ), patch(
            "keisei.sl.prepare.CSAParser", SFENParser
        ):
            with pytest.raises(ValueError, match="Duplicate parser for extension"):
                _build_parser_registry()


class TestValueEncodingCorrectness:
    """H5: Value encoding from side-to-move perspective (W/D/L)."""

    def _make_game_file(self, tmp_path, outcome_str, num_moves=4):
        """Create an SFEN game file with a given outcome and number of moves."""
        moves = ["7g7f", "3c3d", "2g2f", "8c8d", "6g6f", "4c4d"][:num_moves]
        content = f"result:{outcome_str}\nstartpos\n" + "\n".join(moves) + "\n"
        games_dir = tmp_path / "games"
        games_dir.mkdir(exist_ok=True)
        (games_dir / "test.sfen").write_text(content)
        return games_dir

    def test_win_black_value_encoding(self, tmp_path):
        """WIN_BLACK: black-to-move positions get value_cat=0 (W), white gets 2 (L)."""
        games_dir = self._make_game_file(tmp_path, "win_black", num_moves=4)
        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
        )
        dataset = SLDataset(output_dir)
        assert len(dataset) == 4

        for i in range(4):
            item = dataset[i]
            value_cat = item["value_target"].item()
            if i % 2 == 0:  # black to move
                assert value_cat == 0, f"Move {i} (black-to-move): expected W(0), got {value_cat}"
            else:  # white to move
                assert value_cat == 2, f"Move {i} (white-to-move): expected L(2), got {value_cat}"

    def test_win_white_reverses_assignment(self, tmp_path):
        """WIN_WHITE: black-to-move positions get value_cat=2 (L), white gets 0 (W)."""
        games_dir = self._make_game_file(tmp_path, "win_white", num_moves=4)
        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
        )
        dataset = SLDataset(output_dir)
        assert len(dataset) == 4

        for i in range(4):
            item = dataset[i]
            value_cat = item["value_target"].item()
            if i % 2 == 0:  # black to move
                assert value_cat == 2, f"Move {i} (black-to-move): expected L(2), got {value_cat}"
            else:  # white to move
                assert value_cat == 0, f"Move {i} (white-to-move): expected W(0), got {value_cat}"

    def test_draw_produces_value_cat_1_for_all(self, tmp_path):
        """DRAW: all positions get value_cat=1 regardless of side to move."""
        games_dir = self._make_game_file(tmp_path, "draw", num_moves=4)
        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
        )
        dataset = SLDataset(output_dir)
        assert len(dataset) == 4

        for i in range(4):
            item = dataset[i]
            value_cat = item["value_target"].item()
            assert value_cat == 1, f"Move {i}: expected Draw(1), got {value_cat}"

    def test_balanced_position_is_zero_even_in_a_decisive_game(self, tmp_path):
        games_dir = self._make_game_file(tmp_path, "win_black", num_moves=4)
        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
        )
        dataset = SLDataset(output_dir)
        assert len(dataset) == 4

        for i in range(4):
            assert dataset[i]["score_target"].item() == 0.0

    def test_draw_scores_are_post_move_material_seen_by_mover(self, tmp_path):
        games_dir = tmp_path / "games"
        games_dir.mkdir()
        (games_dir / "draw.sfen").write_text("result:draw\nstartpos\n7g7f\n3c3d\n8h2b+\n8c8d\n")
        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(games_dir)],
            output_dir=str(output_dir),
            min_ply=1,
        )
        dataset = SLDataset(output_dir)
        # Capturing the bishop swings 8 + 8 points, promoting adds another 2.
        np.testing.assert_allclose(
            [dataset[i]["score_target"].item() for i in range(4)],
            np.array([0, 0, 18, -18]) / SCORE_NORMALIZATION,
        )


class TestShardMetadataGuard:
    """Tests for shard_meta.json placeholder guard."""

    def test_prepare_writes_shard_meta_json(self, sample_sfen_dir, tmp_path):
        output_dir = tmp_path / "processed"
        prepare_sl_data(
            game_sources=[str(sample_sfen_dir)],
            output_dir=str(output_dir),
            min_ply=2,
        )
        meta_path = output_dir / "shard_meta.json"
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text())
        assert meta["placeholder"] is False
        assert meta["num_shards"] == 1
        assert meta["num_games"] == 1
        assert meta["num_positions"] == len(SLDataset(output_dir)) == 4
        assert meta["score_normalization"] == SCORE_NORMALIZATION

    def test_legacy_placeholder_shards_are_rejected(self, tmp_path):
        (tmp_path / "shard_meta.json").write_text('{"placeholder": true, "num_shards": 1, "num_games": 1}')
        (tmp_path / "shard_000.bin").write_bytes(bytes(RECORD_SIZE))
        with pytest.raises(ValueError, match="placeholder"):
            SLDataset(tmp_path)

    def test_regeneration_replaces_legacy_metadata_and_shards(self, sample_sfen_dir, tmp_path):
        output_dir = tmp_path / "processed"
        output_dir.mkdir()
        (output_dir / "shard_meta.json").write_text('{"placeholder": true}')
        (output_dir / "shard_002.bin").write_bytes(bytes(RECORD_SIZE))
        prepare_sl_data(
            game_sources=[str(sample_sfen_dir)],
            output_dir=str(output_dir),
            min_ply=2,
        )
        dataset = SLDataset(output_dir)
        assert len(dataset) == 4
        assert dataset[0]["observation"].any()

    def test_extra_stale_shard_is_not_silently_loaded(self, sample_sfen_dir, tmp_path):
        output = tmp_path / "processed"
        prepare_sl_data([str(sample_sfen_dir)], str(output), min_ply=1)
        (output / "shard_004.bin").write_bytes(bytes(RECORD_SIZE))
        with pytest.raises(ValueError, match="num_shards"):
            SLDataset(output)

    def test_interrupted_publication_is_not_trainable(self, tmp_path):
        (tmp_path / "shard_meta.json").write_text('{"incomplete": true}')
        (tmp_path / "shard_000.bin").write_bytes(bytes(RECORD_SIZE))
        with pytest.raises(ValueError, match="Incomplete shard set"):
            SLDataset(tmp_path)

    def test_no_metadata_file_allows_loading(self, tmp_path):
        """SLDataset loads normally when shard_meta.json is absent."""
        # Empty dir with no shards and no meta — should not raise
        dataset = SLDataset(tmp_path)
        assert len(dataset) == 0

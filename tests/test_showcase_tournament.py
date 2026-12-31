"""Spectator tournaments use only the unrated showcase queue and saved games."""

from __future__ import annotations

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from starlette.websockets import WebSocketDisconnect

from keisei.db import _connect, init_db, read_league_data
from keisei.db.showcase import (
    MAX_SHOWCASE_QUEUE_DEPTH,
    cancel_match,
    claim_next_match,
    cleanup_orphaned_games,
    complete_queue_entry,
    create_showcase_game,
    mark_game_completed,
    queue_match,
    queue_tournament,
    read_queue,
    read_queue_and_tournament,
)
from keisei.server.app import TEST_ALLOWED_HOSTS, _poll_showcase, create_app


@pytest.fixture
def roster(db: Path) -> str:
    path = str(db)
    with _connect(path) as conn:
        conn.executemany(
            "INSERT INTO league_entries (id, display_name, status, architecture, model_params, checkpoint_path, created_epoch) "
            "VALUES (?, ?, ?, 'resnet', '{}', 'weights.pt', 0)",
            [(1, "A", "active"), (2, "B", "active"), (3, "C", "active"), (4, "D", "retired")],
        )
    return path


def _start_game(path: str, match: dict[str, Any]) -> int:
    black, white = match["entry_id_1"], match["entry_id_2"]
    return create_showcase_game(
        path, queue_id=match["id"], entry_id_black=black, entry_id_white=white,
        elo_black=1000, elo_white=1000, name_black="ABC"[int(black) - 1], name_white="ABC"[int(white) - 1],
    )


def test_websocket_validates_and_restores_unrated_round_robin(roster: str, ws_connect: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    before = read_league_data(roster)
    monkeypatch.setattr("keisei.server.app.SHOWCASE_POLL_INTERVAL_S", 999)
    app = create_app(roster, allowed_hosts=TEST_ALLOWED_HOSTS)
    request = {"type": "request_showcase_tournament", "request_id": "cup", "entry_ids": ["3", 1, "2"], "speed": "fast"}
    with ws_connect(app) as ws:
        assert ws.receive_json()["showcase"]["tournament"] is None
        for invalid in (
            {"entry_ids": "123"}, {"entry_ids": [1, 2]}, {"entry_ids": [1, 2, 3, 4]}, {"entry_ids": [1, "01", 2]},
            {"entry_ids": [True, 2, 3]}, {"entry_ids": [1.0, 2, 3]}, {"entry_ids": [1, 2, 2**63]},
            {"entry_ids": [1, 2, 4]}, {"entry_ids": [1, 2, 99]}, {"speed": []}, {"speed": "turbo"}, {"rated": True},
        ):
            ws.send_json({**request, **invalid})
            error = ws.receive_json()
            assert error["type"] == "showcase_error" and error["request_id"] == "cup"
        for key in ("entry_ids", "speed", "request_id"):
            ws.send_json({k: value for k, value in request.items() if k != key})
            assert ws.receive_json()["type"] == "showcase_error"
        assert read_queue_and_tournament(roster) == ([], None)

        ws.send_json(request)
        ack = ws.receive_json()
        assert ack["type"] == "showcase_tournament_queued" and ack["request_id"] == "cup"
        queue = read_queue(roster)
        assert ack["queue_ids"] == [row["id"] for row in queue]
        assert [(q["entry_id_1"], q["entry_id_2"], q["speed"]) for q in queue] == [
            ("3", "1", "fast"), ("1", "2", "fast"), ("2", "3", "fast"),
        ]

    results = ["black_win", "draw", "white_win"]
    game_ids = []
    for queue_id, result in zip(ack["queue_ids"], results, strict=True):
        match = claim_next_match(roster)
        assert match and match["id"] == queue_id
        gid = _start_game(roster, match)
        game_ids.append(gid)
        mark_game_completed(roster, gid, result, 0)
        complete_queue_entry(roster, queue_id)
    init_db(roster)
    with ws_connect(create_app(roster, allowed_hosts=TEST_ALLOWED_HOSTS)) as ws:
        showcase = ws.receive_json()["showcase"]
        assert showcase["queue"] == []
        assert showcase["tournament"]["id"] == ack["tournament_id"]
        games = showcase["tournament"]["games"]
        assert [(g["name_black"], g["name_white"]) for g in games] == [("C", "A"), ("A", "B"), ("B", "C")]
        assert [g["game_id"] for g in games] == game_ids
        assert [g["status"] for g in games] == results
    assert read_league_data(roster) == before


def test_legacy_queue_capacity_and_competing_requests(roster: str) -> None:
    for _ in range(3):
        queue_match(roster, "1", "2", "slow")
    original = read_queue(roster)
    with _connect(roster) as conn:
        conn.execute("DROP TABLE showcase_tournament_games")
    init_db(roster)
    with pytest.raises(ValueError, match="slots"):
        queue_tournament(roster, [1, 2, 3], "normal")
    assert read_queue_and_tournament(roster) == (original, None)

    # Claiming an ordinary game frees a pending slot. A single match and a
    # full tournament can now each fit, but never both.
    assert claim_next_match(roster)
    with ThreadPoolExecutor(max_workers=2) as pool:
        cup = pool.submit(queue_tournament, roster, [1, 2, 3], "normal")
        single = pool.submit(queue_match, roster, "1", "2", "fast", max_pending=MAX_SHOWCASE_QUEUE_DEPTH)
    queue, tournament = read_queue_and_tournament(roster)
    if tournament:
        assert cup.result()[1] == [q["id"] for q in queue[3:]]
        assert len(queue[3:]) == 3 and isinstance(single.exception(), ValueError)
    else:
        assert [q["id"] for q in queue[3:]] == [single.result()]
        assert isinstance(cup.exception(), ValueError)


def test_failed_write_rolls_back_earlier_pairings(roster: str) -> None:
    with _connect(roster) as conn:
        conn.execute(
            "CREATE TRIGGER reject_third BEFORE INSERT ON showcase_queue WHEN NEW.entry_id_1 = '3' "
            "BEGIN SELECT RAISE(ABORT, 'interrupted'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
        queue_tournament(roster, [1, 2, 3], "normal")
    assert read_queue_and_tournament(roster) == ([], None)


def test_live_tournament_cannot_be_replaced_and_unplayed_games_do_not_score(roster: str) -> None:
    first, (a, b, c) = queue_tournament(roster, [1, 2, 3], "slow")
    assert cancel_match(roster, a)
    with pytest.raises(ValueError, match="in progress"):
        queue_tournament(roster, [3, 2, 1], "fast")
    assert claim_next_match(roster)["id"] == b
    complete_queue_entry(roster, b)  # Model loading failed before a game was created.
    match = claim_next_match(roster)
    assert match and match["id"] == c
    game_id = _start_game(roster, match)
    with pytest.raises(ValueError, match="in progress"):
        queue_tournament(roster, [3, 2, 1], "fast")
    cleanup_orphaned_games(roster)
    queue, tournament = read_queue_and_tournament(roster)
    assert not queue and tournament and tournament["id"] == first
    assert [(g["queue_id"], g["game_id"], g["status"]) for g in tournament["games"]] == [
        (a, None, "cancelled"), (b, None, "failed"), (c, game_id, "abandoned"),
    ]
    second, _ = queue_tournament(roster, [3, 2, 1], "fast")
    assert second != first
    assert read_queue_and_tournament(roster)[1]["id"] == second


@pytest.mark.asyncio
async def test_status_pushes_results_even_if_active_id_and_queue_do_not_change(roster: str, monkeypatch: pytest.MonkeyPatch) -> None:
    tournament_id, (a, b, c) = queue_tournament(roster, [1, 2, 3], "normal")
    match = claim_next_match(roster)
    assert match and match["id"] == a
    statuses: list[dict[str, Any]] = []

    class Socket:
        async def send_json(self, frame: dict[str, Any]) -> None:
            if frame["type"] != "showcase_status":
                return
            statuses.append(frame)
            if len(statuses) == 1:
                # A game starts and finishes between polls, before its queue row closes.
                mark_game_completed(roster, _start_game(roster, match), "white_win", 0)
            elif len(statuses) == 2:
                complete_queue_entry(roster, a)
                assert cancel_match(roster, b)
                assert cancel_match(roster, c)
            else:
                raise WebSocketDisconnect()

    monkeypatch.setattr("keisei.server.app.SHOWCASE_POLL_INTERVAL_S", 0.001)
    with pytest.raises(WebSocketDisconnect):
        await asyncio.wait_for(_poll_showcase(Socket(), asyncio.Lock(), roster), timeout=2)
    assert statuses[0]["queue"] == statuses[1]["queue"]
    assert all(s["active_game_id"] is None and s["tournament"]["id"] == tournament_id for s in statuses)
    assert [[g["status"] for g in s["tournament"]["games"]] for s in statuses] == [
        ["running", "pending", "pending"], ["white_win", "pending", "pending"], ["white_win", "cancelled", "cancelled"],
    ]

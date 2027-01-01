"""Trial branches must never write into the parent league or into one another."""

import fcntl
import json
import sqlite3
import tomllib
from contextlib import closing
from pathlib import Path

import pytest
import torch

from keisei.config import load_config
from keisei.db import init_db
from keisei.training.checkpoint import save_checkpoint
from keisei.training.opponent_store import OpponentStore
from scripts.ply_trial import CHECKPOINTS, DB, _completed_ply, _preflight, main, prepare, run


@pytest.fixture
def musashi(tmp_path: Path) -> tuple[Path, Path, str]:
    pytest.importorskip("shogi_gym")
    original = tmp_path / "parent #1"
    (original / DB).parent.mkdir(parents=True)
    source = original / "train.toml"
    source.write_text('''[training]
num_games = 64
max_ply = 512
checkpoint_dir = "checkpoints/league/"
[training.algorithm_params]
batch_size = 1024
[display]
db_path = "data/keisei-league.db"
[model]
architecture = "se_resnet"
[league]
enabled = true
tournament_enabled = true
tournament_mode = "sidecar"
tournament_device = "cpu"
[league.dynamic]
training_enabled = false
''')
    db = str(original / DB)
    init_db(db)
    weights = original / CHECKPOINTS
    with torch.random.fork_rng(devices=[]):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        model(torch.ones(1, 1)).sum().backward()
        optimizer.step()
        for epoch in (400, 800, 1000):
            save_checkpoint(weights / f"epoch_{epoch - 1:05d}.pt", model, optimizer, epoch, epoch * 513, architecture="mlp")
        with OpponentStore(db, str(weights / "league")) as store:
            entry = store.add_entry(model, "mlp", {}, 400)
            store.retire_entry(entry.id, "old benchmark")
    with closing(sqlite3.connect(db)) as parent, parent:
        parent.execute("""INSERT INTO training_state(id,config_json,display_name,model_arch,algorithm_name,
                        started_at,current_epoch,current_step,checkpoint_path)
                        VALUES(1,'{}','trial','mlp','katago_ppo','2027-01-01',1000,513000,?)""", (str(weights / "epoch_00999.pt"),))
        identity = parent.execute("SELECT league_id FROM league_writer_receipt").fetchone()[0]
    return source, Path(entry.checkpoint_path), identity


def test_three_arms_relocate_weights_and_resume_state_without_sharing_writers(tmp_path: Path, musashi) -> None:
    source, original_entry, identity = musashi
    identities = {identity}
    root = tmp_path / "trial"
    prepare(source, root)
    for name, cap, scale in [("control", 512, 512), ("extended", 768, 768), ("fixed", 768, 512)]:
        arm = root / name
        config = load_config(arm / "train.toml").training
        assert (config.max_ply, config.move_count_scale, config.steps_per_epoch) == (cap, scale, 512)
        with closing(sqlite3.connect(arm / DB)) as fork:
            identities.add(fork.execute("SELECT league_id FROM league_writer_receipt").fetchone()[0])
            cp, budget = fork.execute("SELECT checkpoint_path,total_epochs FROM training_state").fetchone()
            snapshot = Path(fork.execute("SELECT checkpoint_path FROM league_entries").fetchone()[0])
        assert budget == 1100 and Path(cp).parent == arm / CHECKPOINTS
        assert snapshot.is_relative_to(arm) and not snapshot.samefile(original_entry)
        state = torch.load(cp, map_location="cpu", weights_only=True)
        assert state["step"] == 513000 and state["optimizer_state_dict"]["state"][0]["step"] == 1
    assert len(identities) == 4
    with pytest.raises(FileExistsError):
        prepare(source, root)


def test_opponent_pilot_isolates_four_identical_horizons_and_full_rl_starts(tmp_path: Path, musashi) -> None:
    source, original_entry, identity = musashi
    template = source.read_text().replace("max_ply = 512", "max_ply = 512\nsteps_per_epoch = 512\nmove_count_scale = 512")
    source.write_text(template.replace("[league]", '[league]\nopponent_policy = "league"'))
    root = tmp_path / "policies"
    main([str(root), "--opponent-policies", "--prepare-from", str(source)])
    manifest = json.loads((root / "trial.json").read_text())
    expected = {"control": "league", "stable": "stable", "self_play": "self_play", "hybrid": "hybrid"}
    assert manifest["opponent_policies"] == expected
    identities = {identity}
    original = source.parent / CHECKPOINTS / "epoch_00999.pt"
    for name, policy in expected.items():
        arm = root / name
        text = tomllib.loads((arm / "train.toml").read_text())
        assert text["league"]["opponent_policy"] == policy and text["run"]["default_epochs"] == 100
        cfg = load_config(arm / "train.toml")
        t = cfg.training
        assert (t.max_ply, t.move_count_scale, t.steps_per_epoch) == (512, 512, 512)
        assert (t.num_games, t.algorithm_params["batch_size"]) == (64, 1024)
        assert cfg.league.enabled and cfg.league.tournament_enabled
        assert (cfg.league.tournament_mode, cfg.league.tournament_device) == ("sidecar", "cpu")
        with closing(sqlite3.connect(arm / DB)) as db:
            identities.add(db.execute("SELECT league_id FROM league_writer_receipt").fetchone()[0])
            epoch, budget, cp = db.execute("SELECT current_epoch, total_epochs, checkpoint_path FROM training_state").fetchone()
            snapshot = Path(db.execute("SELECT checkpoint_path FROM league_entries").fetchone()[0])
        assert snapshot.is_relative_to(arm) and not snapshot.samefile(original_entry)
        assert (epoch, budget, Path(cp)) == (1000, 1100, arm / CHECKPOINTS / original.name)
        assert not Path(cp).samefile(original) and Path(cp).read_bytes() == original.read_bytes()
    assert len(identities) == 5
    _preflight(root, manifest)

    # Same cap, steps and batch size do not make a swapped policy safe to resume.
    config = root / "stable/train.toml"
    saved = config.read_bytes()
    config.write_bytes((root / "control/train.toml").read_bytes())
    with pytest.raises(RuntimeError, match="configuration for stable"):
        _preflight(root, manifest)
    config.write_bytes(saved)
    (root / "self_play" / CHECKPOINTS / original.name).write_bytes((root / "references/epoch_00799.pt").read_bytes())
    with pytest.raises(RuntimeError, match="starting weights for self_play"):
        _preflight(root, manifest)


def test_after_ply_persists_and_requires_matching_completed_idle_pilot(tmp_path: Path, musashi) -> None:
    source, _, _ = musashi
    ply, root = tmp_path / "ply", tmp_path / "opponents"
    prepare(source, ply)
    main([str(root), "--prepare-from", str(source), "--opponent-policies", "--after-ply", str(ply)])
    manifest = json.loads((root / "trial.json").read_text())
    lock = ply / "trial.lock"
    lock.touch()
    with pytest.raises(RuntimeError, match="Unfinished ply"):
        run(root)
    assert not (root / "control/train.log").exists()
    for arm in ("control", "extended", "fixed"):
        (ply / arm / "complete").touch()
    report = {"arms": {arm: {"status": "complete"} for arm in ("control", "extended", "fixed")}, "paired": {"status": "partial"}}
    (ply / "report.json").write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match="Incomplete ply"):
        run(root)
    report["paired"]["status"] = "complete"
    (ply / "report.json").write_text(json.dumps(report))
    with lock.open("rb") as active:
        fcntl.flock(active, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="still running"):
            run(root)
    with _completed_ply(ply, manifest), lock.open("rb") as restart:
        with pytest.raises(BlockingIOError):
            fcntl.flock(restart, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest["reference_sha256"]["epoch_00999.pt"] = "unrelated"
    with pytest.raises(RuntimeError, match="same source"):
        with _completed_ply(ply, manifest):
            pytest.fail("A different epoch-1000 checkpoint cannot satisfy the dependency")

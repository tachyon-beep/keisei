"""Horizon branches must never write into the parent league or into one another."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
import torch

from keisei.config import load_config
from keisei.db import init_db
from keisei.training.checkpoint import save_checkpoint
from keisei.training.opponent_store import OpponentStore
from scripts.ply_trial import CHECKPOINTS, DB, prepare


def test_three_arms_relocate_weights_and_resume_state_without_sharing_writers(tmp_path: Path) -> None:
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
        identities = {parent.execute("SELECT league_id FROM league_writer_receipt").fetchone()[0]}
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
        assert snapshot.is_relative_to(arm) and not snapshot.samefile(entry.checkpoint_path)
        state = torch.load(cp, map_location="cpu", weights_only=True)
        assert state["step"] == 513000 and state["optimizer_state_dict"]["state"][0]["step"] == 1
    assert len(identities) == 4
    with pytest.raises(FileExistsError):
        prepare(source, root)

"""The training run list served to the web UI (see `list_training_runs`)."""

import json

from server import app


def test_a_resumed_run_sorts_by_when_it_was_resumed(tmp_path, monkeypatch):
    logs, checkpoints = tmp_path / "logs", tmp_path / "checkpoints"
    logs.mkdir()
    monkeypatch.setattr(app, "CHECKPOINT_ROOT", checkpoints)
    for name in (
        "20261218-161303",
        "20261218-161303-from1500",
        "20261219-100731",
        "20261219-162125",
        # Resumed, but its config doesn't say when: stays at its own time.
        "20261107-194817-from160",
    ):
        (logs / f"validation-{name}.csv").touch()
    run_dir = checkpoints / "20261218-161303"
    run_dir.mkdir(parents=True)
    # The first resume was restarted; the second one wrote the log.
    resumes = [
        {"at": "2026-12-19T19:24:01", "from_iter": 1500},
        {"at": "2026-12-19T19:26:30", "from_iter": 1500},
    ]
    (run_dir / "config.json").write_text(json.dumps({"resumes": resumes}))

    runs = app.list_training_runs(logs)

    assert [(r["name"], r["started"]) for r in runs] == [
        ("20261218-161303-from1500", "20261219-192630"),
        ("20261219-162125", "20261219-162125"),
        ("20261219-100731", "20261219-100731"),
        ("20261218-161303", "20261218-161303"),
        ("20261107-194817-from160", "20261107-194817"),
    ]


def test_metrics_are_one_list_per_column(tmp_path):
    log = tmp_path / "train.csv"
    # The last row is cut short, as when read while training is writing it.
    log.write_text("iter,loss,approx_kl\n1,0.5,nan\n2,,0.01\n3,0.25\n")

    assert app._read_metrics_csv(log) == {
        "iter": [1, 2, 3],
        "loss": [0.5, None, 0.25],
        "approx_kl": [None, 0.01, None],
    }
    log.write_text("iter,loss\n")
    assert app._read_metrics_csv(log) == {"iter": [], "loss": []}
    assert app._read_metrics_csv(tmp_path / "missing.csv") == {}

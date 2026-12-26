from src import ablation


def test_restart_only_does_the_missing_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ablation, "CONFIGS", [{"num_trees": 1}, {"num_trees": 2}, {"num_trees": 3}])
    out = tmp_path / "ablation.csv"
    command = ["--datasets", "toy", "--seeds", "0", "--jobs", "1", "--out", str(out)]

    assert ablation.main(command) == 0
    first = out.read_bytes().splitlines(keepends=True)
    assert len(first) == 4  # header and 3 runs

    # Simulate a stop in the middle of the last write.
    out.write_bytes(b"".join(first[:-1]) + first[-1][:20])
    assert ablation.main(command) == 0
    assert "2 already saved, 1 to do" in capsys.readouterr().out
    second = out.read_bytes().splitlines(keepends=True)
    assert second[:-1] == first[:-1]  # the saved lines, times included, did not change
    assert second[-1].rsplit(b",", 1)[0] == first[-1].rsplit(b",", 1)[0]  # same run, same AUC

    # Nothing is left to do.
    assert ablation.main(command) == 0
    assert "3 already saved, 0 to do" in capsys.readouterr().out
    assert out.read_bytes().splitlines(keepends=True) == second

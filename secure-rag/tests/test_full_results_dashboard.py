from app.main import _select_metrics_file


def _write_result(directory, filename):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text("{}", encoding="utf-8")
    return path


def test_prefers_newest_full_experiment_over_reduced_results(tmp_path):
    reduced_dir = tmp_path / "results"
    full_dir = tmp_path / "results_full"
    _write_result(reduced_dir, "experiment_results_20261210_150000.json")
    newest_full = _write_result(full_dir, "experiment_results_20261210_120000.json")

    assert _select_metrics_file(reduced_dir, full_dir) == newest_full


def test_falls_back_to_reduced_results_without_full_experiment(tmp_path):
    reduced_dir = tmp_path / "results"
    full_dir = tmp_path / "results_full"
    newest_reduced = _write_result(reduced_dir, "experiment_results_20261210_150000.json")
    _write_result(full_dir, "smoke_results_20261210_160000.json")

    assert _select_metrics_file(reduced_dir, full_dir) == newest_reduced

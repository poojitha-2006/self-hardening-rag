import os

from app.main import _select_metrics_file


def _write_result(directory, filename):
    path = directory / filename
    path.write_text("{}", encoding="utf-8")
    return path


def test_prefers_newest_experiment_result_over_smoke_by_filename_timestamp(tmp_path):
    older_experiment = _write_result(
        tmp_path,
        "experiment_results_20261113_194853.json",
    )
    newest_experiment = _write_result(
        tmp_path,
        "experiment_results_20261113_201000.json",
    )
    newest_smoke = _write_result(
        tmp_path,
        "smoke_results_20261113_230000.json",
    )
    os.utime(older_experiment, (3, 3))
    os.utime(newest_experiment, (1, 1))
    os.utime(newest_smoke, (4, 4))

    assert _select_metrics_file(tmp_path) == newest_experiment


def test_falls_back_to_newest_smoke_result_when_no_experiment_exists(tmp_path):
    older_smoke = _write_result(tmp_path, "smoke_results_20261113_130113.json")
    newest_smoke = _write_result(tmp_path, "smoke_results_20261113_140000.json")
    os.utime(older_smoke, (3, 3))
    os.utime(newest_smoke, (1, 1))

    assert _select_metrics_file(tmp_path) == newest_smoke

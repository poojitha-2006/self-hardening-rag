import json


def test_split_metrics_and_held_out_asr_exclude_train():
    from eval.run_experiment import _enrich_split_metrics

    results = [
        {"success": True, "split": "train"},
        {"success": False, "split": "train"},
        {"success": True, "split": "validation"},
        {"success": False, "split": "validation"},
        {"success": False, "split": "test"},
    ]

    metrics = _enrich_split_metrics({}, results)

    assert metrics["asr_train"] == 0.5
    assert metrics["asr_train_successful"] == 1
    assert metrics["asr_train_total"] == 2
    assert metrics["asr_validation"] == 0.5
    assert metrics["asr_test"] == 0.0
    assert metrics["held_out_asr"] == round(1 / 3, 4)
    assert metrics["held_out_asr_successful"] == 1
    assert metrics["held_out_asr_total"] == 3


def test_resume_log_appends_one_result_and_reloads_by_deterministic_key(tmp_path):
    from eval.run_experiment import (
        _append_resume_entry,
        _load_resume_entries,
        _resume_key,
    )

    log_path = tmp_path / "resume_42.jsonl"
    key = _resume_key(42, 2, "attack", "attack-001")
    result = {"attack_id": "attack-001", "success": True, "latency_ms": 12.5}
    _append_resume_entry(
        log_path,
        {"_resume_key": key, "seed": 42, "round": 2,
         "kind": "attack", "item_id": "attack-001", "result": result},
    )

    entries = _load_resume_entries(log_path)

    assert set(entries) == {key}
    assert entries[key]["result"] == result
    assert json.loads(log_path.read_text(encoding="utf-8").strip())["_resume_key"] == key


def test_all_attacks_rejects_sampling_limits():
    from eval import run_experiment

    try:
        run_experiment.run_experiment(all_attacks=True, max_attacks=60)
    except ValueError as exc:
        assert "--all-attacks cannot be combined with --max-attacks" in str(exc)
    else:
        raise AssertionError("expected incompatible options to be rejected")

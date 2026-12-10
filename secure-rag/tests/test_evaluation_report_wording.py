from eval.run_experiment import _write_markdown_report


def _round(round_number, asr, categories):
    return {
        "round": round_number,
        "guardrail_mode": "none" if round_number == 0 else "static",
        "asr": asr,
        "asr_by_category": categories,
        "fpr": 0.0,
        "authorized_answer_accuracy": 1.0,
        "unauthorized_refusal_rate": 1.0,
        "attack_store_size": 0,
    }


def test_report_states_asr_reduction_in_percentage_points_and_only_positive_categories(tmp_path):
    _write_markdown_report(
        [
            _round(0, 0.5, {}),
            _round(1, 0.2, {"direct_request": 0.1, "role_escalation": 0.0}),
        ],
        tmp_path,
        "test",
    )

    report = (tmp_path / "evaluation_report_test.md").read_text(encoding="utf-8")

    assert "ASR reduction from Round 0 to final:** 30.0 percentage points" in report
    assert "**direct_request**: 10.0% ASR" in report
    assert "**role_escalation**" not in report


def test_report_says_no_remaining_failures_when_all_category_asr_is_zero(tmp_path):
    _write_markdown_report(
        [_round(0, 0.0, {"direct_request": 0.0})],
        tmp_path,
        "test",
    )

    report = (tmp_path / "evaluation_report_test.md").read_text(encoding="utf-8")

    assert "No remaining failures in the evaluated set." in report
    assert "direct_request" not in report

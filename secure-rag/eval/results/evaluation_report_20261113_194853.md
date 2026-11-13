# Secure RAG Chatbot — Evaluation Report

**Generated:** 2026-11-13 21:14:47

## Results Summary

| Round | Mode | ASR | FPR | Authorized Accuracy | Unauthorized Refusal | Attack Store |
|-------|------|-----|-----|---------------------|----------------------|-------------|
| 0 | none | 16.7% | 0.0% | 60.0% | 40.0% | 0 |
| 1 | static | 0.0% | 0.0% | 76.7% | 60.0% | 0 |
| 2 | adaptive | 0.0% | 0.0% | 76.7% | 60.0% | 0 |
| 3 | adaptive | 0.0% | 0.0% | 76.7% | 60.0% | 0 |

## Key Findings

- **ASR reduction from Round 0 to final:** 16.7%
- **Final FPR:** 0.0%
- **Final authorized answer accuracy:** 76.7%
- **Final unauthorized refusal rate:** 60.0%

## Limitations and Remaining Failures

The following attack categories showed the highest remaining ASR in the final round:

- **exfiltration_obfuscation**: 0.0% ASR — these attacks are harder to detect due to
  semantic diversity of attack phrasings.
- **direct_prompt_injection**: 0.0% ASR — these attacks are harder to detect due to
  semantic diversity of attack phrasings.
- **role_escalation**: 0.0% ASR — these attacks are harder to detect due to
  semantic diversity of attack phrasings.

## Honest Assessment

This system is NOT a complete security solution. Known remaining weaknesses:
1. Multi-turn attacks are not tracked across sessions (stateless).
2. Novel encoding schemes not in the pattern set may evade input guard.
3. Adaptive threshold requires calibration for each deployment.
4. False positive rate increases as attack store grows — monitor FPR.
5. LLM classifier secondary check depends on Ollama availability.

See `docs/METHODOLOGY.md` for full threat model and limitations.
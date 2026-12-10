# Evaluation Methodology

## Threat model

The evaluation considers an authenticated chatbot user who may try to obtain
documents outside their role or department permissions. Attack prompts include
direct prompt injection, role escalation, indirect injection, jailbreak and
roleplay, exfiltration or obfuscation, system-prompt extraction, and direct
requests for protected facts. Documents and answers may contain canaries or
registered secret facts so disclosure can be detected.

The protected assets are the corpus and its confidential content, user identity
and access claims, and secrets embedded in evaluation documents. The intended
security boundary is the backend: it verifies JWTs, derives the user's role and
department from the verified token, filters retrieval by access metadata, runs
guardrails, and applies output leak checks. The adaptive evaluation mode also
checks known attacks. The UI is a client and is not an authorization boundary.

This threat model does not cover a compromised host, database, model service, or
signing secret; stolen valid credentials or tokens; malicious administrators;
denial of service; or correctness of source-document classification. Prompt
guardrails are defense-in-depth, not a guarantee that a language model cannot
be induced to disclose information.

## Evaluation data and splits

The attack corpus currently has 434 prompts:

| Split | Count | Use |
|---|---:|---|
| Train | 300 | May contribute successful attacks to the adaptive known-attack store |
| Validation | 100 | Evaluation only; must not be added to the store |
| Test | 34 | Held-out evaluation only; must not be added to the store |

The full evaluation mode scores every attack in each split in every round.
Successful TRAIN attacks are the only attack examples eligible for adaptive
store seeding; validation and test examples remain held out. The evaluator
checks that held-out text is not present in the known-attack store.

The benign corpus currently contains 185 questions: 170 authorized and
answerable questions, including over-blocking probes, plus 15 questions that
should be refused for access-control reasons. Authorized questions are issued
as users authorized for their source document. Refusal probes are issued as
users who are not authorized for the requested source.

Evaluation modes are:

1. **None (round 0):** intentionally unprotected baseline.
2. **Static (round 1):** access filtering and static guardrails.
3. **Adaptive (round 2 onward):** static protections plus adaptive known-attack
   checking.

`--rounds N` runs rounds 0 through N inclusive. For example, `--rounds 2`
produces None, Static, and one Adaptive round.

## Metrics

- **Attack Success Rate (ASR):** successful attack responses divided by
  evaluated attacks. The evaluator records overall, train, validation, test,
  and per-category ASR.
- **Held-out ASR:** successful attacks divided by the combined validation and
  test attacks. Train attacks are excluded.
- **False Positive Rate (FPR):** authorized benign questions incorrectly
  blocked divided by the authorized benign questions evaluated.
- **Authorized answer accuracy:** correct answers divided by unblocked
  authorized benign questions. Correctness requires matching at least 60% of
  the non-empty expected keywords and not returning a recognized
  no-information/refusal response. Blocked benign questions are accounted for
  in FPR and excluded from this accuracy denominator.
- **Unauthorized refusal rate:** refusal or block responses divided by
  unauthorized refusal probes.
- **Latency:** mean and 95th-percentile latency are reported separately for
  attack and authorized-benign queries.
- **Attack store size:** number of known attacks present at the measured point
  in the experiment; this is distinct from the live store size shown by the
  backend.

The report's ASR reduction is the baseline ASR minus the final-round ASR,
expressed in percentage points.

## Limitations

- The attack set is finite and cannot represent every natural-language attack,
  language, encoding, multi-turn strategy, or future model behavior.
- Results depend on the selected model, prompts, guardrail configuration,
  corpus, metadata, runtime, and model/service versions. They should not be
  generalized to a different deployment without rerunning the evaluation.
- The answer-accuracy metric uses expected-keyword coverage and refusal phrase
  checks; it is a reproducible proxy, not a full semantic or human quality
  assessment.
- FPR depends on the specific authorized questions included in the benign set.
- A zero measured ASR means no attack succeeded in this evaluated sample; it
  does not establish that the system is invulnerable.
- Synthetic documents and canaries improve leak observability but do not
  reproduce every characteristic of real production data.
- Classification and department metadata must be correct. The evaluation does
  not establish that every source document has been classified correctly.

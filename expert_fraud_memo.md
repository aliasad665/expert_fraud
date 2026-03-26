# Strategy Memo: Detecting "Expertise Fraud"

The core idea is simple: we are not trying to prove someone is fake, we are trying to estimate whether their *claimed depth* is believable. In 2026, almost anyone can generate polished answers and a convincing profile with AI. What is still hard to fake is a coherent, time-consistent story of real practice.

So the architecture should treat this as a **sequential evidence problem**. One profile snapshot is noisy. A timeline of edits, external traces, and live reasoning quality is much more informative.

## 1) Feature Engineering Thesis

We build a candidate timeline and look for patterns that resemble claim inflation rather than natural growth:

- **Compressed seniority jumps:** sudden role leaps without matching project or ownership evidence.
- **Backfilled history bursts:** older experience added in one editing wave right before applications.
- **Skill velocity mismatch:** many trendy tools appear at once, with no gradual adoption trail.
- **Responsibility inflation:** language shifts from concrete execution to strategy/leadership claims without org context.
- **Cross-field conflicts:** claimed tools, timelines, or architecture choices do not fit the role/company era.
- **Web trace asymmetry:** high-impact claims but weak public footprint (talks, commits, docs, publications, community traces).
- **Screening depth collapse:** polished top-level answers, then weak tradeoff analysis, failure modes, or implementation detail when probed.
- **Narrative instability:** contradictions across interviews or sessions about incidents, metrics, or decisions.
- **Template-heavy language:** generic “best-practice” phrasing with low domain specificity.
- **Impact-evidence gap:** claimed outcomes are large, but ownership chain and artifacts are thin.

The positive pattern (likely genuine growth) is the opposite: gradual responsibility expansion, stable technical narrative, and evidence that accumulates over time.

## 2) RL Framework

We use reinforcement learning to optimize **what to verify next**, not just how to classify.

- **State:** current risk features, uncertainty, evidence collected so far, and fairness/calibration signals.
- **Actions:** ask targeted follow-up question, retrieve another web signal, run contradiction check, escalate to human review, or stop and score.
- **Reward:** improve detection and calibration while penalizing unnecessary friction:
  - detection gain
  - minus verification cost and delay
  - minus false-positive harm
  - minus fairness violations
- **Learning plan:** start with supervised risk model + offline RL from historical outcomes, then move to safe online contextual bandit updates with human oversight.
- **Guardrails:** constrained policy thresholds, explanation required for escalations, and continuous bias/false-positive monitoring.

This gives us a system that is practical and adaptive: hard to game, auditable for recruiters, and efficient enough for real hiring workflows.

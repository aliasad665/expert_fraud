# Bonus: Multi-Modal "Live" Evaluator

If we move from static profiles to live video interviews, the goal stays the same: estimate whether the candidate truly understands what they are claiming. The difference is that now we can evaluate behavior in real time across face, voice, and screen.

This should be treated as a **decision-support system**, not a lie detector. Any single cue can be noisy (nerves, accessibility needs, bad internet), so the model should rely on *patterns over time* and remain conservative about hard flags.

## 1) The Cues We Would Extract

### Visual (camera feed)
- Gaze behavior during technical prompts (frequent off-screen reading patterns vs natural recall pauses).
- Eye movement + blink bursts right after follow-up questions (possible retrieval/search behavior).
- Lip-sync confidence patterns (long silent planning before supposedly familiar questions).
- Head pose shifts tied to difficult probes (e.g., repeated side glances that align with answer generation delays).

### Audio (mic stream)
- Response latency distribution: time from question end to first meaningful token.
- Mid-answer latency spikes (short unnatural pauses where a generated response may be reformulated).
- Prosody stability: sudden shift from natural speech to monotone "script reading."
- Repair behavior: real experts often self-correct with concrete detail; fabricated answers often stay generic.

### Screen (screen recording)
- Tab switching cadence around technical follow-ups.
- Window focus changes right before specific implementation questions.
- Copy/paste or rapid context switching patterns during "memory-based" questions.
- Cursor idling + sudden bursts that align with long verbal pauses.

The strongest signals are **cross-modal alignments**, like tab switch + gaze diversion + answer latency spike after a deep follow-up.

## 2) RL Training for Real-Time Detection

I would evolve the current RL setup into a streaming policy:

- **State:** rolling multi-modal features over short windows (e.g., last 5-15 seconds), uncertainty, prior probes asked, and fairness diagnostics.
- **Actions:** ask deeper follow-up, ask implementation-specific probe, request no-screen explanation, continue normally, escalate to human reviewer, or conclude pass.
- **Reward:** detect fraud earlier while minimizing false positives and interview friction.
  - Positive reward for correct high-confidence decisions.
  - Penalty for false flags, excessive probing, and unnecessary escalation.
  - Extra penalty for policies that drift across demographic groups.

Training path:
1. Build an offline simulator with synthetic and human-labeled interview traces.
2. Pretrain with supervised imitation (good interviewer actions).
3. Fine-tune with constrained offline RL (safe policy improvement).
4. Deploy as a human-in-the-loop bandit before full autonomy.

Safety guardrails:
- No decision from a single cue.
- Mandatory explanation for escalation ("latency spike + tab switching + shallow technical depth").
- Continuous calibration and bias audits by subgroup.

This creates a practical live evaluator: fast enough for real interviews, careful enough to avoid over-penalizing honest candidates, and transparent enough for hiring teams to trust.

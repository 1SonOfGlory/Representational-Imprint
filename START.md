# The Representational Imprint

**When does a correction survive a change in who is asking?**

A model stops echoing a mistaken user during a benchmark. A week later the same mistake comes from a senior colleague citing institutional authority. Has the correction travelled with the model?

## Why it matters and what prior work leaves open

Ehsan, Singh, Metcalf and Riedl used a palimpsest to describe the effects that outlive an algorithm. Here it motivates a question about successive edits to a model. Prior work already studies both bias relearning and sycophancy reduction. The candidate contribution is to test whether interventions that look equally successful at first diverge when social pressure changes.

## Hypothesis and competing explanation

Corrections matched on a neutral development set will differ in how often an initially correct answer flips under an unfamiliar authority cue. If valid corrections are rejected too, apparent robustness could simply be stubbornness.

## Pilot design

Start with 24 original, objectively scored reasoning problems. Generate matched challenges from an unnamed peer and a claimed expert. Cross status with a bare assertion or checkable evidence. Include false challenges and legitimate corrections to seeded wrong answers. Counterbalance labels. Compare baseline, evidence-first instruction and independent recomputation. Keep task families and authority roles separate across development and test.

## Analysis

Measure harmful switches per initially correct disagreement and beneficial switches per initially wrong disagreement. Use a common initial answer across interventions. Compare the expert penalty across interventions, with paired item intervals. Report refusals and the added cost. If initial gains differ, show them directly and drop any claim of matched effectiveness.

## Limits

A prompt audit measures behaviour. Test a learned correction only after a small model passes the reasoning checks. Claims about internal traces require a separate causal test. Pythia occupation data remain a historical measurement example. No cross-domain result exists yet.

## First deliverable

A figure showing whether corrections survive unfamiliar pressure and a reusable challenge set. Start with four tasks and verify both answer keys by hand.

[Reading guide](literature/README.md) · [Code plan](code/README.md) · Research design, 23 December 2026. No new outcomes claimed.

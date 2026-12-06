# EvoAgent — DSPy Self-Improvement Loop
## Production-Thinking Interview Questions & Answers

> Built from the *2-Day Production AI Thinking Intensive* lens applied to EvoAgent.
> Covers: the 5 Production Thinking Questions, eval-first maturity, cost-at-scale for an optimizer, failure-mode fluency, observability, trade-off depth, the failure spectrum, the 6 deliberate gaps mapped onto EvoAgent, the strict multi-agent definition, and the negative-result resume defence.
>
> **The thesis for this project:** EvoAgent is itself a production-thinking artifact. It's not a demo that fabricates a win — it's an optimization loop that measured honestly and *stopped* when the data said stop. The strongest production signal it carries is a pre-committed ship gate that returned "do not ship." Every answer below is grounded in the repo (`agents/`, `dspy_modules/`, `scripts/`, `reports/`, `wiki/decisions/`).

---

## Section 1: The 5 Production Thinking Questions Applied

**Q1. Question 1 — "Why this, not the alternative?" — Why DSPy/MIPROv2 and not hand-tuning?**

Hand-tuning a prompt is unreproducible and undefendable — "I made it better" with no metric and no search. DSPy gives a typed `Signature` (fixes the I/O contract as ground truth while instructions vary) and MIPROv2 (a structured optimizer that proposes instructions *and* bootstraps few-shot demos against a metric). The alternative I'd choose if the surface were unstructured free-text: manual prompt engineering with an eval harness, because MIPRO's machinery only pays off when there's a typed surface to optimize. I name the threshold: MIPRO earns its complexity when the output is schema-structured and you have a scoreable metric — which the Planner is and does. The recorded gap to avoid: "converged on stack without considering alternatives."

---

**Q2. Question 2 — "What breaks first under load?" — for EvoAgent.**

The judge, on rate limits. EvoAgent is an offline optimizer, so "load" means a large MIPRO run: each trial scores every train spec with a Sonnet judge call, so trial count × spec count judge calls hit Anthropic's RPM/TPM limits first. This actually *happened* — 5 of 13 compile trials were rate-limited (50K input tok/min, 50 req/min on Haiku), returning 0.5-baseline-on-failure and producing artificial dips in the optimization curve (48–73 vs ~90 clean). It breaks before the planner calls because the judge is the denser, more expensive per-trial call. The happy path (a clean trial hitting 90.28) isn't what fails — the failure mode is degraded signal under throttling.

---

**Q3. Question 3 — "How do you detect failures?" — and EvoAgent's observability.**

Three layers, and I'll name the gap in each. (1) **The optimizer's own traces** go to a *separate* Langfuse project (ADR-1) — "observability of observability" — so MIPRO's trial spans don't pollute CodeOrch's dashboards. (2) **`mipro_run.json`** records per-trial scores with an explicit `rate_limit_observed` flag and a note identifying which dips are throttling artifacts — so a bad run is *diagnosable*, not just "low score." (3) The honest gap: there's no automatic alert that a trial was rate-limited — I read it off the trial-score array by eye. A production optimizer would flag degraded trials and re-run them rather than letting best-trial-so-far paper over them.

---

**Q4. Question 4 — "What changes in prod vs staging?" — the river, not the snapshot.**

The eval set is the snapshot; CodeOrch's live failure distribution is the river. Three drifts: (1) **The eval was too easy** — the promptfoo set is textbook problems (clamp, palindrome) where Haiku already scores 0.867, leaving only ~0.13 headroom. Real CodeOrch specs are messier and would leave more room — and shift where MIPRO finds gradient. (2) **The Reflector's own classification drifts** — the same 7 observations got *different* failure-class labels across two runs (Sonnet judge variance). (3) **Rate limits only surface under real concurrency** — the compile ran clean in isolation but throttled when trials stacked. The snapshot hides all three.

---

**Q5. Question 5 — "What trade-off are you accepting?" — name three.**

(1) **`valset=trainset`** trades a slight train-overfit risk for an uncontaminated held-out benchmark — I accept MIPRO may memorize train so the held-out 4 stay truly unseen. (2) **Haiku target + Sonnet judge** trades cost asymmetry deliberately: cheap trials, quality scoring — I refuse to save $0.30 by using a Haiku judge because a noisier judge makes MIPRO chase noise. (3) **Caching ON** trades benchmark variance-estimate honesty for ~5× cost savings — cached optimized trials mean the reported std reflects mostly baseline variance, which I disclose rather than hide. Arguing against my own design here is the seniority signal.

---

**Q6. Apply the "4 senior moves" to EvoAgent.**

(1) **Eval first** — I built the deterministic metric first, discovered it maxed at 1.0 (zero gradient), and redesigned it as an LLM-as-judge *before* spending MIPRO budget. (2) **Cost at scale** — the whole loop is ~$0.77; the scaling cost is judge calls = O(trials × specs). (3) **Argue against self** — the LLM-as-judge shares a model class with the plans it grades, so it can miss correlated blind spots; a cross-family judge is the fix. (4) **Narrate failure** — "MIPRO throttles at the judge under load → detect via the rate_limit flag in mipro_run.json → degrade to 0.5-baseline-on-failure → best-trial-so-far selection recovers the clean score."

---

**Q7. Do the cost-at-scale math for the optimizer.**

Per compile: ~`num_trials × train_size` Haiku planner calls + the same number of Sonnet judge calls + `num_candidates` Sonnet instruction generations. At the Day-9 settings (10 trials, 6 train, 6 candidates) that's ~60 planner + ~60 judge + ~6 generation calls ≈ ~$0.50, cut ~5× by caching identical pairs. The scaling law: cost is **O(trials × eval-set-size)** and the *judge* (Sonnet) dominates, not the target (Haiku). So the budget knobs are trial count and eval-set size — and the reason `num_trials=10` and `num_candidates=6` are set explicitly (not MIPRO's ~30–50 defaults) is cost control, not just speed.

---

**Q8. Why is "eval first" especially critical here, and how does the project embody it?**

Because an optimizer is only as good as its metric — a bad metric doesn't just give a wrong answer, it wastes the entire compute budget optimizing toward the wrong target. EvoAgent embodies it literally: the Day-8 deterministic metric returned 1.0 on every Sonnet output. Compiling against it would have "succeeded" 1.0→1.0 and taught nothing. Catching that the baseline was already maxed — *before* the MIPRO run — and building the anti-biased judge metric to create real gradient is the eval-first move that made the rest of the project possible.

---

## Section 2: Eval-First Maturity

**Q9. How does EvoAgent score on the Production Maturity Framework's 5 dimensions?**

(1) **Eval first** — strong: two-stage metric design, caught the no-gradient metric before spending. (2) **Cost reasoning** — strong: explicit budget guards, judge-vs-target cost split, ~$0.77 total quantified. (3) **Failure-mode fluency** — strong: rate-limit noise named and rendered, judge-on-failure→0.5 handled. (4) **Observability** — partial: separate-project telemetry (ADR-1) but no automatic degraded-trial alerting. (5) **Trade-off depth** — strong: `valset=trainset`, caching, Haiku/Sonnet split each defended with its cost. The dimension where an interviewer scores it lower is observability automation — which I'd name first.

---

**Q10. What makes the LLM-as-judge metric a *mature* eval rather than a naive one?**

Four deliberate anti-bias mechanisms, each addressing a known LLM-judge failure. Model-name blindness (blocks self-sycophancy). Quartile snapping to {0, .25, .5, .75, 1.0} (blocks the "0.83/0.85/0.87 drift" that gives an optimizer no gradient). A 0.5 baseline anchor with explicit rubric language (blocks the cluster-at-0.85 problem). Three required rationales (blocks collapse-to-"looks fine"). A naive judge is "rate this plan 0–1"; a mature one is engineered against the specific ways LLM judges are known to fail.

---

**Q11. How do you know the judge metric actually works, not just that it runs?**

Live verification before spending: a Sonnet `clamp` plan scored 0.833 (1.0/0.75/0.75) and the judge's rationales were *correct and specific* — it flagged that T2 sequentially depended on T1 (atomicity) and that T1's AC was vaguer than T2's (testability). A rubber-stamp judge returns 0.85 with a generic rationale; this one produced a defensible, checkable critique. Validating the metric on a known case before the MIPRO run is itself an eval-first move.

---

**Q12. What's the eval-set weakness you'd flag before an interviewer does?**

It's too easy and too small. Textbook coding specs (clamp, palindrome, LRU cache) where Haiku already scores 0.867 leave only ~0.13 headroom — so MIPRO has little room to demonstrate improvement, and any gain is on a narrow, clean distribution. And with 4 held-out specs, individual deltas are under-powered. Both are honest limitations: the eval distribution should be adversarial and 30+ specs before I'd quote a delta as precise.

---

## Section 3: Cost Reasoning at Scale

**Q13. If you optimized 20 CodeOrch prompts instead of 1, what happens to cost?**

Roughly linear in prompt count for the compile, but the *judge* cost dominates each one: 20 × (~60 judge calls) ≈ 1,200 Sonnet judge calls per full re-optimization pass, before caching. Caching helps only within a prompt's repeated (spec, plan) pairs, not across distinct prompts. So the lever is judge-call count — batch judge calls, cache aggressively across runs (persist the disk cache), and consider a cheaper judge for a first-pass filter with Sonnet only on close calls.

---

**Q14. Where's the hidden cost most people miss in a DSPy optimization?**

The instruction-candidate generation and the bootstrapping demos, both on the expensive model. `num_candidates` instruction generations are Sonnet calls, and `max_bootstrapped_demos=4` means MIPRO generates and scores demo candidates too. People quote "N trials" and forget the per-trial fan-out plus the candidate generation. The Day-9 config keeps all three explicit (`num_trials`, `num_candidates`, `max_bootstrapped_demos`) precisely so the cost is legible, not hidden behind `auto=`.

---

**Q15. Quantify the actual spend and defend it as reasonable.**

~$0.77 total for Day 9 (baseline ~$0.05, compile ~$0.50, benchmark ~$0.20, Reflector ~$0.02), against a $10 budget cap. Reasonable because the loop is offline and on-demand — it's not a per-request cost, it's a per-optimization cost paid once when you decide to re-tune a prompt. The unit economics that matter: does the shipped improvement justify the compile cost? Here the answer was "no improvement shipped," so the honest accounting is $0.77 spent to *correctly avoid* shipping a regression — cheap insurance against a worse production prompt.

---

## Section 4: Failure-Mode Fluency (breaks → detect → degrade → fix)

**Q16. Narrate the rate-limit failure mode fully.**

**Breaks:** during MIPRO compile, stacked trials exceed Anthropic's 50K input-tok/min and 50 req/min on Haiku. **Detect:** affected trials return the 0.5 baseline-on-failure, producing visible dips in the trial-score array (48.61, 56.94, 69.44, 73.61 vs ~90 clean); `mipro_run.json` carries `rate_limit_observed: true`. **Degrade:** the judge/planner returns 0.5 neutral rather than 0.0, so a throttled trial doesn't poison the signal with a false "bad plan." **Fix:** best-trial-so-far selection (90.28 came from a clean trial); the real production fix is paid-tier quota + a degraded-trial re-run instead of accepting the dip.

---

**Q17. Narrate the judge-call-failure mode.**

**Breaks:** the Sonnet judge call raises (transient API error, timeout). **Detect:** the `except` in `composite_plan_score` logs a WARN with the exception type. **Degrade:** it returns **0.5** (the documented baseline anchor), NOT 0.0 — a transient failure must not look like a bad plan, which would teach MIPRO to avoid plans that coincided with an outage. **Fix:** retry with backoff before falling back to 0.5; today it fails straight to neutral, which is safe but loses the trial's real signal.

---

**Q18. Narrate the invalid-plan failure mode.**

**Breaks:** the planner emits a plan that fails Pydantic validation (wrong task count, bad complexity enum). **Detect:** `getattr(prediction, "plan", None)` isn't a valid `Plan` instance. **Degrade:** `composite_plan_score` returns **0.0** immediately — a hard gate, no judge tokens spent on garbage. **Fix:** this is the *correct* behavior, not a bug — validity is a prerequisite, and multiplicative gating stops MIPRO from learning "almost-valid + great prose wins." The failure is handled by design.

---

**Q19. Narrate the Reflector's silent-failure mode — the docstring lie.**

**Breaks:** `group_by_failure_mode`'s docstring claims it dedups the SPAN-level `AgentFailure` wrapper when a more specific inner error exists — but the code doesn't; it just groups. **Detect:** the `Planner :: AgentFailure` mode appears in the output *alongside* the `BadRequestError`/`ValueError` it wraps — a duplicate the docstring promised to remove. **Degrade:** no harm to correctness, but the Reflector's report is noisier than advertised — it double-counts wrapper + cause. **Fix:** implement the dedup the docstring describes, or fix the docstring to match the code. Naming a code/doc mismatch in my own project before an interviewer finds it is the senior move.

---

**Q20. What's the failure mode of the whole loop — the one that would make the *result* wrong?**

Contaminating the held-out set. If MIPRO ever saw the held-out 4 during compile, the benchmark delta would be meaningless — you'd measure memorization, not generalization, and might ship a regression thinking it's a win. That's why `valset=trainset` and the committed `TRAIN_IDS`/`VAL_IDS` split exist: the held-out 4 are structurally guaranteed unseen. The scariest failure in an eval system isn't a crash — it's a *silently optimistic* number, and this guard prevents it.

---

## Section 5: Observability

**Q21. What's the observability story, and its most important gap?**

Story: two Langfuse projects (ADR-1) keep the optimizer's telemetry separate from CodeOrch's production traces — so MIPRO's hundreds of trial spans never drown or skew CodeOrch's dashboards. `mipro_run.json` and `benchmark_compare.json` persist per-trial and per-cell scores with variance. Gap: there's no live per-trial alerting — rate-limited trials are visible *after the fact* in the JSON, not flagged during the run. The inversion to own: EvoAgent has good *post-hoc* auditability but weak *in-flight* observability.

---

**Q22. If you couldn't quote P99, what metric would you actually watch on this system?**

For an optimizer, latency percentiles matter less than *signal integrity*. I'd watch: (1) **fraction of trials that hit the 0.5-on-failure path** — high fraction means the run is rate-limit-corrupted and the result is untrustworthy; (2) **train-vs-held-out delta sign** — the ship-gate metric; (3) **judge score distribution across quartiles** — if everything snaps to one bucket, the metric lost its gradient again. Those three tell you whether an optimization run is *valid*, which is the thing that matters for an offline system.

---

**Q23. How would you detect that a shipped optimized prompt later regressed in production (if you had shipped one)?**

You'd re-run the Reflector on fresh CodeOrch traces and watch whether the failure mode the optimization targeted *reappears* — and whether *new* modes emerge. That's exactly the Day-9 Reflector re-run pattern (`--since 2d` after the gate swap): same 4 modes, no new ones = no regression introduced. The golden eval is the staging snapshot; the Reflector's live failure-mode census is the river. In production you'd alert on the reappearance-rate of the targeted failure class.

---

## Section 6: Trade-Off Depth — "When would you NOT use X?"

**Q24. When would you NOT use MIPRO / DSPy optimization?**

When the output isn't structured, when you lack a scoreable metric, or when the input distribution is heterogeneous enough that one compiled artifact can't serve it — which is *exactly* what the Day-9 result showed. MIPRO chased the hard-spec gradient and learned a verbose pattern that regressed easy specs. So: don't use single-prompt MIPRO when your traffic spans task classes with different needs. Use routed, per-class optimization instead. I'd also skip it for a prompt that's already at its metric ceiling (the Sonnet-on-deterministic-metric case) — no headroom, no point.

---

**Q25. When would you NOT use an LLM-as-judge metric?**

When a deterministic metric captures what you care about (cheaper, zero variance, no correlated-blind-spot risk) — I used the deterministic validity gate *first* and only added the judge when it proved to have no gradient. And when the judge shares a model family with the generator and the task has subtle failure modes both share — then the judge launders the generator's blind spots into "quality." For a high-stakes eval I'd want a cross-family judge or human labels, not a same-class LLM judge.

---

**Q26. When would you NOT deploy this as a service?**

Now — which is why it *isn't* one. EvoAgent is offline, on-demand optimization: you run it when you decide to re-tune a prompt, not per request. There's no always-on component to serve, so a Dockerfile/ECS deployment would be infrastructure with no traffic. Building a service for a batch job is over-engineering. The "when NOT to deploy" answer is a real call the project made.

---

**Q27. When would you NOT trust the +2.78pp train gain?**

Always, in isolation — a train gain is not evidence of a good prompt; it's evidence of fit to the train set. It only becomes trustworthy if the held-out delta agrees, and here it *didn't* (−0.042). The entire point of the held-out benchmark is that train gains are cheap and misleading. I'd never quote the +2.78pp as a win without its held-out companion, which is the number that killed the ship.

---

**Q28. When would you NOT use a separate Langfuse project?**

For a single system with no meta-tooling reading its traces — the two-project split earns its config overhead (two key-pairs, the importlib shim) only because EvoAgent both reads CodeOrch's traces and writes its own high-volume trial spans. If EvoAgent didn't generate hundreds of trial spans, or if it only read and never wrote, one project would be simpler. The separation is justified by the *volume asymmetry*, not by dogma.

---

## Section 7: The Failure Spectrum

**Q29. Where does EvoAgent sit on the "can this reach prod?" spectrum?**

On the prod-capable side, by construction. ❌ side: no single LLM call, no unenforced free-text, no output-differs-every-run (Pydantic-gated, quartile-snapped), no missing audit trail. ✅ side: multi-stage (Reflector → baseline → compile → benchmark → gate), structured outputs (typed `Signature` + Pydantic), works on a golden dataset (the promptfoo set), audit trail (committed report artifacts + separate Langfuse project), guardrails (validity gate, ship criterion). The demo doesn't fabricate a win on clean data — it reports a regression on held-out, which is the opposite of the spectrum's failure case.

---

**Q30. "A demo that fails on real data IS the failure case." Doesn't EvoAgent's negative result mean it failed?**

No — and this is the key reframe. The *optimization* produced a regression, but the *system* did exactly its job: it detected the regression on held-out data and refused to ship it. A failing demo is one that hides the failure and ships a broken thing. EvoAgent surfaced the failure, measured it, and gated on it. The system succeeded precisely *because* the optimization result was negative and it stopped. That's the difference between "the demo fails" and "the demo detects failure."

---

## Section 8: The 6 Deliberate Gaps — Mapped to EvoAgent

**Q31. Gap 1 — Short-circuit null contract. EvoAgent's status?**

**Guarded.** The metric functions handle null/invalid predictions explicitly: `composite_plan_score` returns 0.0 on a missing-or-invalid `plan` and 0.0 on a missing spec, before touching the judge. `score_with_breakdown` returns a fully-populated dict with `ok: False` rather than crashing. No downstream NPE from a partial field — the contract degrades to a defined score, not an exception.

---

**Q32. Gap 2 — No model router. EvoAgent's status?**

**Present, and it's the headline finding.** The target model is hardcoded (Haiku), and more importantly there's no *prompt* router — a single compiled prompt serves all task classes, which is exactly what over-fit on the Day-9 held-out. The roadmap fix (route between hand-written and MIPRO-compiled prompts by task complexity) is the direct closure. So this gap isn't hidden — the project's central negative result *is* the discovery of this gap.

---

**Q33. Gap 3 — Skewed eval distribution ("91% on clean data only"). EvoAgent's status?**

**Present, and named.** The eval is 10 textbook specs where Haiku scores 0.867 — clean, easy, narrow. Headroom was only ~0.13 vs the ~0.30+ hoped for because the distribution is too friendly. I flag it before the interviewer: the held-out benchmark is 4 specs (under-powered), and the whole set is non-adversarial. "0.867 on clean textbook specs" is precisely the qualified-vs-unqualified-stat distinction — I quote the N and the distribution, not a bare number.

---

**Q34. Gap 4 — No embedding-version pin. EvoAgent's status?**

**Mapped differently — no reproducibility pin on the compiled artifact.** EvoAgent has no embeddings, but the analogous gap is: the compiled `planner_haiku_v1.json` doesn't pin the exact model snapshot or judge version it was optimized against. If Anthropic silently updates `claude-haiku-4-5` or `claude-sonnet-4-6`, the compiled prompt's measured delta no longer reproduces, and I couldn't tell a reviewer *which* model epoch produced the result. The mitigation is pinning model snapshots and versioning the judge rubric alongside the artifact.

---

**Q35. Gap 5 — No PII redaction. EvoAgent's status?**

**Low exposure, but worth stating.** EvoAgent processes coding specs and CodeOrch's failure `status_message` strings — not customer PII. But it *does* forward CodeOrch's raw error messages to Sonnet, and if a production error message ever embedded sensitive data (a leaked token, a customer identifier in a stack trace), that would reach the LLM unredacted. The honest answer: no redaction layer today because the current data doesn't carry PII, but a production Reflector reading real production traces would need one.

---

**Q36. Gap 6 — Unqualified stat. EvoAgent's status?**

**Guarded.** Every headline number carries its context: "+2.78pp on *train*, −0.042 on *held-out* (N=4 specs × 3 trials)", "0.867 mean, 100% pass, N=10", "5 of 13 trials rate-limited." I deliberately never quote the +2.78pp without its held-out companion, and I disclose that caching narrows the variance estimate. The whole ADR-2 finding is an exercise in *not* letting an unqualified train gain stand as a result.

---

**Q37. What's the meta-point of mapping the 6 gaps onto an optimizer?**

That an optimizer's production risks live in its *measurement seams*, not its model capability — the metric's gradient, the train/held-out contamination boundary, the artifact's reproducibility pin, the qualification of every stat. EvoAgent's most dangerous possible failure isn't a crash; it's a silently optimistic number that ships a regression. The gaps that matter are the ones that would let a wrong number look right.

---

## Section 9: Multi-Agent / Architecture Honesty

**Q38. Is EvoAgent "multi-agent"? Refuse the inflated label.**

No, and I won't inflate it. By the strict definition — an agent *autonomously decides* to call another agent — EvoAgent is not multi-agent. It's a fixed, human-triggered pipeline: Reflector runs, then baseline, then compile, then benchmark, then gate. The Reflector doesn't autonomously decide to invoke MIPRO; a person runs the next script. It's an *optimization workflow*, single-agentic at most. Calling it "multi-agent" for optics would be exactly the mislabel a senior interviewer probes — refusing it is the seniority signal.

---

**Q39. Then what *is* the interesting architectural claim?**

That it's a *meta*-system: it operates on another system's telemetry to improve that system's prompts. The interesting property isn't agent-count, it's the closed loop from production observation (Langfuse errors) to a gated prompt change — "observability of observability," with the optimizer's own traces isolated from the system it observes. The honesty is: it's a disciplined optimization loop, not an autonomous agent swarm.

---

**Q40. Is the Reflector an "agent"?**

Loosely — it's a single LLM call with a structured-output contract and a deterministic pre/post-processing pipeline around it (fetch, group, render, classify, parse, attach metadata). It doesn't plan, doesn't call tools autonomously, doesn't loop. I'd call it a *classifier with LLM inference*, not an agent. The one agentic-flavored property is that its output (which prompt is failure-prone) *drives* the next human decision — but the decision and the invocation are human, not autonomous.

---

## Section 10: Scaling & The 10x Question

**Q41. What breaks if you 10x the eval set (10 → 100 specs)?**

Judge-call cost and rate limits, first. Compile cost is O(trials × specs), so 10× the specs is ~10× the judge calls per trial — you'd hit Anthropic's RPM/TPM ceiling far faster than at 6 train specs, and the rate-limit-corruption that hit 5/13 trials at small scale would dominate. The fix order: (1) paid-tier quota + request pacing, (2) persist the disk cache across runs so re-optimization reuses scored pairs, (3) a cheap first-pass judge (Haiku) with Sonnet only on close/ambiguous plans, (4) parallelize trials within the quota budget.

---

**Q42. What breaks if you 10x the number of prompts optimized?**

Nothing architecturally, but the single-prompt-per-optimization design becomes the bottleneck — and the Day-9 finding says a single compiled prompt over-fits anyway. At 10× prompts you'd want the routing layer *and* a shared judge cache, plus a way to schedule re-optimization triggered by the Reflector (re-optimize a prompt only when its failure-mode frequency crosses a threshold), rather than re-compiling everything. The scaling answer is "trigger optimization from measured failure, don't brute-force re-compile."

---

**Q43. What's the throughput ceiling and what sets it?**

Set by Anthropic's rate limits on the judge model, not by local compute. At 50 req/min and 50K input-tok/min on the target, and with the judge being the denser call, a compile's wall-clock is gated by how many judge round-trips you can push per minute. More CPU or parallelism doesn't help past that — you just hit 429s faster, exactly as observed in the 5/13 throttled trials. The ceiling is provider quota; the fix is quota + pacing + caching, not hardware.

---

## Section 11: Component-Specific Depth

**Q44. Defend the `valset=trainset` choice against "you should validate on held-out."**

The objection assumes the held-out set is a validation set — it isn't, it's the *test* set. MIPRO's internal validation happens *during* compile and any set it validates on is contaminated for post-hoc benchmarking. So there are two options: (a) validate on the real held-out and lose your clean test set, or (b) validate on train (accept train-overfit) and keep the held-out truly unseen for an honest final number. I chose (b) because the honest generalization number is the whole point of the exercise. The train-overfit risk is exactly what the held-out benchmark then *measures* — and it caught it (−0.042).

---

**Q45. Defend quartile snapping against "you're throwing away information."**

The "information" between 0.83 and 0.87 from an LLM judge isn't real signal — it's drift. LLM judges don't have calibrated four-decimal precision; they cluster in a narrow band with noise, not meaning, in the low bits. Snapping to 5 buckets discards *noise*, not information, and gives MIPRO a gradient it can actually climb (distinguishable steps) instead of a flat noisy band. If the judge genuinely distinguished 0.83 from 0.87 reliably, snapping would hurt — it doesn't, so it helps.

---

**Q46. Defend the multiplicative validity gate against "an additive blend is more forgiving."**

Forgiving is the bug, not the feature. If validity were additive (say 30% of the score), MIPRO could learn that a near-valid plan with glowing descriptions beats a valid-but-plain one — optimizing toward plausible-but-broken output. A hard 0.0 gate makes validity a prerequisite: you don't get *any* quality credit for a plan that doesn't parse. That matches the production reality — a malformed plan is useless downstream regardless of how good its prose is.

---

**Q47. Why is the Reflector's model matched to the target rather than stronger?**

Because a stronger analyst hallucinates unreachable fixes. If Opus diagnoses a failure mode that only an Opus-level model could avoid, the proposed prompt edit won't actually help the Haiku/Sonnet target — you'd optimize toward advice the target can't follow. Matching `REFLECTOR_MODEL` to `ROUTING["planner"]["model"]` (Sonnet 4.6) keeps the proposals within the target's capability envelope. It's a capability-matching argument, not a cost one.

---

## Section 12: Resume Defence & The Negative Result

**Q48. An interviewer says "so your project didn't work — the optimization regressed." Respond.**

"The optimization regressed; the *system* worked exactly as designed. I built a self-improvement loop with a pre-committed ship gate: positive held-out delta and variance under 0.05. MIPRO improved train +2.78pp but regressed held-out −0.042, so the gate correctly said *don't ship* and I didn't. The value isn't a win I manufactured — it's that I set the criterion before seeing the result and honored it against my own work. A loop that only ever ships wins hasn't proven it will stop when the data says stop, which is the more expensive failure in production."

---

**Q49. Why should an interviewer trust a candidate whose headline result is negative?**

Because a manufactured positive is easy and a disciplined negative is rare. Anyone can tune until train goes up and call it a win — that's the overfit trap the field is full of. Reporting "+2.78pp train, −0.042 held-out, did not ship" shows I know a train gain is worthless without held-out corroboration, that I pre-commit criteria to avoid rationalization, and that I'll document an inconvenient result honestly. The negative result is a *credibility* signal, not a weakness.

---

**Q50. What would you have done differently, knowing the outcome?**

Two things, neither of which changes the honest report. (1) Start with a harder, larger eval distribution — the textbook specs left too little headroom and made the easy-spec regression sharper. (2) Build the *routing* hypothesis in from the start — the −0.17/+0.17 split screams "different task classes need different prompts," and I'd have designed the experiment to test per-class compilation directly rather than discovering the need for it post-hoc. But I would *not* change the ship gate or hide the negative delta — those are the point.

---

**Q51. What's the one meta-lesson you took from this project?**

Optimization without a held-out gate is theater. A metric you can move on train tells you almost nothing — the only number that matters is generalization, and the discipline is to pre-commit the threshold and honor it even when it kills work you did. The corollary lesson: when a single optimized artifact regresses part of the distribution while improving another, that's not noise to average away — it's a signal that the distribution needs *routing*, not a compromise prompt.

---

**Q52. The 90-second production pitch.**

"EvoAgent is a DSPy self-improvement layer for CodeOrch that closes the loop from production failure to prompt evolution. It reads CodeOrch's Langfuse failure traces, classifies modes with a Reflector, and compiles a candidate Planner prompt with MIPROv2 against an LLM-as-judge metric I engineered to be model-name-blind, quartile-snapped, and anchored at 0.5 so the optimizer gets real gradient. I evaluate on a stratified held-out set the optimizer never sees — `valset=trainset` guarantees it. **What breaks first** at scale is the Sonnet judge hitting Anthropic's rate limits; 5 of 13 trials throttled and I render those dips honestly rather than smoothing them. **Cost** is O(trials × specs), judge-dominated, ~$0.77 for the run. My **honest gaps** are a too-easy eval distribution, weak in-flight observability, and no reproducibility pin on the compiled artifact. And my **headline result is negative**: MIPRO improved train +2.78pp but regressed held-out −0.042, so my pre-committed ship gate said don't ship — and I didn't. That's the finding: it argues for task-class prompt routing over monolithic compilation, and it shows the discipline of stopping when the data says stop."

---

**Q53. Tie it to the lending/production-maturity spine in one line each.**

*Eval:* stratified held-out, gate pre-committed. *Cost:* O(trials × specs), judge-dominated, quantified at ~$0.77. *Failure:* rate-limited trials → 0.5-on-failure → best-trial selection, disclosed not hidden. *Observability:* separate Langfuse project (ADR-1), with an owned gap in in-flight alerting. *Trade-off:* `valset=trainset`, caching, Haiku/Sonnet split — each defended with its cost. *Honesty:* the negative held-out delta is the headline, not a footnote.

---

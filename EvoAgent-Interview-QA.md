# EvoAgent — DSPy Self-Improvement Loop
## 100 Interview Questions & Answers

> Covers: the self-improvement loop, the Reflector failure-classifier, the DSPy Planner + typed Signature, the LLM-as-judge composite metric, MIPROv2 compilation, the stratified train/val split, the held-out benchmark, the negative-result ship gate, the dual-Langfuse-project architecture, and the design decisions (ADR-1, ADR-2).
>
> **Grounding note.** Every number, model ID, threshold, and finding below comes from the EvoAgent repo (`agents/`, `dspy_modules/`, `scripts/`, `reports/`, `wiki/`) built Days 8–9 of the sprint. The headline result — MIPRO improved train +2.78pp but regressed held-out −0.042 → prompt NOT shipped — is documented honestly as ADR-2.

---

## Section 1: System Overview & Purpose

**Q1. What is EvoAgent and what problem does it solve?**

EvoAgent is a DSPy self-improvement layer for CodeOrch (a multi-agent code-generation system). It reads CodeOrch's own production failure traces from Langfuse, classifies the failure modes, runs DSPy/MIPROv2 to compile a candidate optimized prompt for the most failure-prone agent (the Planner), and produces a before/after held-out benchmark that decides — against a pre-committed criterion — whether the optimized prompt ships. The problem it solves: a multi-agent system with telemetry but no learning loop is static — it observes its failures but never acts on them. EvoAgent closes that loop from observation to prompt-level evolution.

---

**Q2. What's the one-sentence pitch?**

"A system that reads CodeOrch's Langfuse failure traces, classifies failure modes with a Reflector agent, compiles a candidate Planner prompt with MIPROv2 against an LLM-as-judge metric, and enforces a held-out ship-or-don't-ship gate — which on the real run said *don't ship*, and that negative result is the strongest finding."

---

**Q3. How does EvoAgent relate to CodeOrch? Why two systems?**

CodeOrch is the production system being improved; EvoAgent is the meta-system that improves it. CodeOrch's Quality Gate already does *per-run* self-correction (retry with issues injected). EvoAgent extends that from per-run to *per-prompt*: instead of "this run failed, retry with feedback," it asks "the population of runs is failing on a pattern, rewrite the prompt producing the failures." EvoAgent reads CodeOrch's failure traces and mirrors CodeOrch's Planner contract so before/after comparisons are apples-to-apples — but it never mutates CodeOrch's code directly; it only proposes and benchmarks.

---

**Q4. What is the end-to-end pipeline?**

```
Langfuse traces (level=ERROR, codeorch tag)
  → Reflector (Sonnet 4.6)          [classify failure modes → prompt-edit proposals]
CodeOrch evals/promptfoo.yaml
  → DSPyPlanner (dspy.Module)        [spec → typed Plan]
  → baseline_planner.py              [Haiku baseline, LLM-as-judge metric → 0.867]
  → optimize_planner.py (MIPROv2)    [stratified 6-train/4-val → compiled prompt]
       metric = composite_plan_score (LLM-as-judge)
  → benchmark_compare.py             [4 held-out × 3 trials × 2 variants → HTML]
  → ship gate                        [delta > 0 AND variance < 0.05?]
       → held-out −0.042 → DO NOT SHIP (ADR-2)
```

---

**Q5. What are the three main components?**

1. **Reflector** (`agents/reflector.py`) — reads CodeOrch's error-level Langfuse observations, groups them by `(agent, error_class)`, asks Sonnet 4.6 to emit structured prompt-edit proposals. The "diagnostic left lung."
2. **DSPy Planner** (`dspy_modules/planner.py`) — a `dspy.Module` wrapping CodeOrch's Planner with a typed `Signature` (`spec → Plan`). This is the "student program" MIPRO compiles.
3. **Judge metric** (`dspy_modules/judge.py`) — a 3-axis LLM-as-judge composite (coverage / atomicity / testability). This is the optimization signal MIPRO climbs.

The `scripts/` directory holds the four CLI entry points that chain them: `run_reflector.py`, `baseline_planner.py`, `optimize_planner.py`, `benchmark_compare.py`.

---

**Q6. What is the tech stack and why each piece?**

| Component | Choice | Why |
|---|---|---|
| Optimizer | DSPy MIPROv2 | The Planner's surface is structured (typed `Signature`), so MIPRO can optimize instructions + few-shot demos coherently |
| Target LM | Anthropic Claude Haiku 4.5 (Day 9) | Demoted from Sonnet to create optimization headroom |
| Judge / Reflector LM | Anthropic Claude Sonnet 4.6 | Same class as the agents analyzed — a smarter judge risks flagging failure modes the target can't fix |
| Trace source | Langfuse v4 SDK (`LangfuseAPI`) | Captures `level=ERROR` observations that didn't crash the process — richer signal than pgvector `status='failure'` rows |
| Eval set | CodeOrch `evals/promptfoo.yaml` | Single source of truth — same distribution for training and benchmarking |
| Caching | DSPy default LiteLLM disk cache | MIPRO re-scores identical (signature, input) pairs — cache cuts spend ~5× |

---

**Q7. Why DSPy specifically, and not hand-tuning the prompt?**

Hand-tuning is unreproducible and doesn't scale — you can't defend "I made the prompt better" without a metric and a search. DSPy gives three things: (1) a typed `Signature` that fixes the I/O contract as ground truth while the instructions vary; (2) MIPROv2, a structured optimizer that proposes instruction candidates *and* bootstraps few-shot demos jointly; (3) a metric-driven compile loop, so "better" is a measured number, not a vibe. The Planner is the textbook DSPy use case: structured input (spec) → structured output (plan).

---

**Q8. What was actually built vs. planned? Be honest about scope.**

Built and working end-to-end: the Reflector (with two real runs on live CodeOrch traces), the DSPy Planner + typed Signature, the deterministic baseline metric, the LLM-as-judge metric, the MIPROv2 compile, the stratified split, the held-out benchmark, the HTML report, and the ship gate. What's NOT built: multi-prompt routing (the roadmap answer to the Day 9 finding), a property-based eval suite, and code-level self-improvement (extending the Reflector from prompt edits to source patches). And critically: the optimized prompt itself was NOT shipped to CodeOrch — the data forbade it.

---

## Section 2: The Reflector

**Q9. What does the Reflector do, step by step?**

`reflect()` (`agents/reflector.py`): (1) `fetch_error_observations()` pulls `level=ERROR` observations from CodeOrch's Langfuse project over a time window; (2) `group_by_failure_mode()` groups them by `(agent_name, error_class)`, frequency-sorted worst-first; (3) `_render_input_block()` samples up to 2 representative traces per group with their `status_message`; (4) it sends that report to Sonnet 4.6 with a Reflector system prompt asking for structured `FailureModeProposals` JSON; (5) each proposal carries a `target_section` (rules/format/examples), a drop-in `new_text` prompt edit, and a `rationale`. Metadata (`_meta`) is attached so callers can audit without rerunning the LLM.

---

**Q10. Why is the Langfuse fetch a two-step query?**

Because the list-level API returns sparse rows. `client.trace.list(tags=['codeorch'])` scopes to CodeOrch's traces in the time window but the observations on those list rows are incomplete. The full payload — `level`, `name`, `status_message` — only comes from a per-trace `client.trace.get(trace_id)`. So step 1 collects candidate trace IDs by tag+time; step 2 walks each trace and harvests the ERROR observations. It's a deliberate N+1 pattern forced by the SDK's shape, capped by a `limit` and a page-20 safety.

---

**Q11. How does the Reflector parse an agent name and error class from an observation?**

`_parse_agent_and_class(name, status_message)`. The agent comes from the observation `name`: `agent.Planner.llm` splits on `.` → `Planner`; `codeorch.run` maps to `Orchestrator`. The error class is the type-name prefix of `status_message`: `ValueError: model returned non-JSON...` → `ValueError`, using a heuristic that the head token is one CamelCase Python-exception name (alnum, starts uppercase). Both default to `"unknown"` when the shape doesn't match.

---

**Q12. What did the first real Reflector run find?**

On CodeOrch's last 7 days: **7 error observations → 4 failure modes**.

| Mode | Frequency | Diagnosis |
|---|---|---|
| `Planner :: BadRequestError` | 2 | `temperature` sent to a model that no longer accepts it |
| `QualityGate :: ValueError` | 2 | Sonnet-verdict returned markdown analysis instead of JSON |
| `Planner :: AgentFailure` | 2 | Wrapper-level propagation of the two above |
| `Planner :: RuntimeError` | 1 | The deliberate `BoomCoder` Day-5 failure-isolation drill |

Cost: ~$0.02, ~26s wall clock. The proposed edits for the QualityGate JSON-format issue independently matched a fix already documented manually — the Reflector recovered our own action item from observed behavior alone.

---

**Q13. Why use Sonnet 4.6 as the Reflector, not a stronger model?**

`REFLECTOR_MODEL = ROUTING["planner"]["model"]` = Sonnet 4.6 — the same class as the agents being analyzed. A smarter judge (Opus) risks hallucinating failure modes the target model couldn't actually fix, which would waste the optimization budget chasing a phantom. Matching the analyst to the analyzed keeps the proposals within the target's reach.

---

**Q14. How does the Reflector reuse CodeOrch's code without copying it?**

It loads CodeOrch's `agents/anthropic_client.py` (`call_model`) and `agents/models.py` (`ROUTING`) via an `importlib` shim that registers them under aliased module names (`_codeorch_anthropic_client`, `_codeorch_models`). This dodges the `agents.*` namespace collision — both repos own an `agents/` package, so a plain `import` would clash. The shim keeps a single source of truth for the client and routing table across two repos.

---

**Q15. What's the known bug/debt in the Reflector's grouping?**

Two things. (1) **Docstring/code mismatch**: `group_by_failure_mode`'s docstring claims it "skips the SPAN-level `AgentFailure` wrapper when a more specific GENERATION-level error exists in the same trace" — but the code does no such dedup; it just groups. That's exactly why the `Planner :: AgentFailure` wrapper mode still appears in the results alongside the specific `BadRequestError`/`ValueError` it wraps. A real cleanup item. (2) **Judge variance**: the Day 8→9 re-run produced the same 7 observations / 4 modes but evolved the failure-class labels (`BadRequestError` → `json-format`). Sonnet's classification isn't deterministic across runs.

---

**Q16. Why Langfuse as the trace source rather than CodeOrch's pgvector `agent_context` table?**

The pgvector table records Python-level failures — `status='failure'` with an error string, i.e. things that crashed the agent. Langfuse records *any* observation tagged `level=ERROR`, including LLM-side issues that didn't crash the process: degraded outputs, retry-then-recover paths, upstream span errors. The richer failure signal lives on Langfuse — you want the near-misses, not just the crashes.

---

## Section 3: The DSPy Planner

**Q17. What is the DSPyPlanner and what contract does it expose?**

`DSPyPlanner(dspy.Module)` wraps the spec→plan transformation. `forward(spec)` returns `Prediction(plan=Plan, plan_dict=dict)`. It deliberately mirrors CodeOrch's `Planner.execute` contract so MIPRO before/after comparisons are apples-to-apples: `plan_dict` is the exact dict shape downstream CodeOrch consumers expect.

---

**Q18. Describe the typed Signature and the Pydantic models.**

`SpecToPlan(dspy.Signature)`: `spec: str` (input) → `plan: Plan` (output). `Plan` has `tasks: list[PlanTask]` (validator enforces 1–5 tasks) and run-level `acceptance_criteria: list[str]`. `PlanTask` has `id` (sequential T1/T2/T3), `description`, `language`, `complexity` (validator enforces `easy|medium|hard`), and a per-task `acceptance_criterion`. Pydantic validation is the hard schema gate — anything that parses is structurally valid.

---

**Q19. Why `dspy.Predict` and not `dspy.ChainOfThought`?**

Because CodeOrch's real Planner doesn't ask the model for explicit reasoning. Adding CoT would change the comparison baseline — MIPRO would be optimizing a different program than the one in production. Using `Predict` keeps the wrapped module's behavior aligned with the production Planner, so the measured delta is attributable to the prompt, not to an architecture change. (An A/B of Predict-vs-CoT is a separate, deferred experiment.)

---

**Q20. What is `plan_validity_score` and why did it turn out useless?**

`plan_validity_score` is the Day-8 deterministic baseline metric: the mean of schema-validity, task-count sanity (1–5), and AC-coverage (every task has a non-empty acceptance_criterion + at least one run-level criterion). It's cheap and stable — but Sonnet hits **1.00 on every spec** via schema validation alone. That means zero gradient for MIPRO: nothing to optimize. This was the Day-8 finding and the reason the Day-9 LLM-as-judge metric exists. It's kept as a stable floor, not a search target.

---

**Q21. Why is "the first metric I built was useless" a good interview talking point, not an embarrassment?**

Because catching it *before* spending the optimization budget is the senior move. A no-op metric means a MIPRO run that "succeeds" at 1.0→1.0 and teaches you nothing — you'd have burned dollars and hours proving nothing. Recognizing "the baseline is already maxed, there's no headroom" and redesigning the metric before compiling is exactly the eval-first discipline interviewers test for.

---

**Q22. Where do the specs come from, and why does that matter?**

From CodeOrch's `evals/promptfoo.yaml`, read directly — a single source of truth. This matters because MIPRO *trains* on the same distribution the held-out benchmark *scores* against. If training and benchmarking used different spec sets, any measured delta would conflate optimization gains with distribution shift. Same distribution keeps the comparison honest.

---

## Section 4: The LLM-as-Judge Metric

**Q23. Why an LLM-as-judge metric at all?**

Because the deterministic metric had no gradient (Q20). Plan *quality* — does it cover the spec, are tasks atomic, are acceptance criteria testable — isn't measurable by schema validation. Those are semantic judgments. An LLM judge scores them, giving MIPRO a real signal to climb. The judge measures what Pydantic can't.

---

**Q24. What are the three axes and what does each measure?**

| Axis | Measures | 0.5 anchor |
|---|---|---|
| `spec_coverage` | Does the plan address every requirement, or leave some implicit? | Every requirement at least implied |
| `task_atomicity` | Are tasks self-contained/parallelizable, or do they share state? | Runnable but partially intertwined |
| `acceptance_testability` | Can each AC be a single deterministic assertion? | Most ACs are checkable |

Composite = mean of the three, range [0, 1].

---

**Q25. What are the four deliberate anti-bias measures in the judge?**

1. **Model-name blindness** — the judge sees `(spec, plan_json)` only, NOT the model that produced the plan. Sonnet-judges-Sonnet sycophancy can't kick in if Sonnet doesn't know it's grading its own output.
2. **Quartile snapping** — scores round to {0, 0.25, 0.5, 0.75, 1.0} via a Pydantic `field_validator`. LLM judges drift toward "0.83/0.85/0.87" with no semantic difference; snapping forces 5 distinguishable buckets so MIPRO gets real gradient.
3. **Anchor at 0.5** — the rubric explicitly says "0.5 is a baseline pass; reserve 0.9+ for plans that demonstrably exceed expectations." Without it, judges cluster at 0.85+.
4. **Three independent rationales** — each sub-score requires a one-sentence defense, so the judge can't collapse to "this plan looks fine"; it must defend three numbers separately.

---

**Q26. How does the composite metric handle an invalid plan? Why multiplicative, not additive?**

`composite_plan_score` is a multiplicative gate: if `prediction.plan` isn't a valid `Plan` (or the spec is missing), it returns **0.0** immediately — no judge tokens spent on a malformed plan. Only valid plans reach the judge. Multiplicative, not additive, because validity is a hard prerequisite: you don't want MIPRO learning that "almost-valid plans with great descriptions" can win. Invalid is 0.0, full stop.

---

**Q27. What happens if the judge call itself fails?**

It returns **0.5** (the documented baseline anchor), not 0.0. Rationale: a transient API failure shouldn't look like a bad plan. Scoring a judge outage as 0.0 would inject false negatives into the optimization signal and teach MIPRO to avoid plans that happened to coincide with rate limits. 0.5-on-failure keeps the noise neutral.

---

**Q28. Why is the judge Sonnet and not Haiku, given cost?**

A weaker judge gives a noisier signal, and MIPRO would chase that noise. Across a ~60-call optimization the saving from Haiku (~$0.001 vs ~$0.005/call) is roughly $0.30 — not worth adding variance to the very signal you're optimizing against. The judge is a comprehension task (does the plan cover the spec?), which Sonnet handles well; Opus would over-engineer a task that isn't a generation problem.

---

**Q29. What's the residual bias risk the judge can't fully remove?**

Same-model-class blind spots. Even with model-name blindness, a Sonnet judge and Sonnet-generated plans can share systematic blind spots — the judge might not penalize a failure mode Sonnet itself is prone to, because it shares the same priors. Name-blindness blocks *sycophancy* (grading its own name favorably) but not *correlated errors*. A cross-family judge (a non-Anthropic model) would be the mitigation.

---

**Q30. Give a concrete example of the judge producing a real, defensible critique.**

Live verification before any optimization spend: a Sonnet-generated `clamp` plan scored **0.833** (coverage 1.0 / atomicity 0.75 / testability 0.75). The judge correctly identified that T2 sequentially depended on T1 (atomicity 0.75) and that T1's acceptance criterion was vaguer than T2's (testability 0.75). That's a real critique, not a rubber stamp — it confirmed the metric works before spending on MIPRO.

---

## Section 5: Baseline Measurement

**Q31. What was the Sonnet baseline, and why demote to Haiku?**

On the deterministic metric, Sonnet scored 1.00 everywhere (no headroom). On the LLM-as-judge metric a Sonnet-produced plan scored ~0.833. To give MIPRO meaningful room, the Day-9 target LM was demoted from Sonnet 4.6 to Haiku 4.5. The bet: Haiku-with-optimized-prompt approaches Sonnet quality at ~5× lower cost — the same "compress the cost-quality curve" thesis as Day-7 RouterBench.

---

**Q32. What was the Haiku baseline result?**

On the 10-spec promptfoo set (`reports/baseline_judge_haiku.json`): **mean composite 0.867, 100% pass rate**, ~$0.05, 84s wall clock. Two specs scored 0.67 — `medium/typescript/debounce` and `hard/python/rate_limiter` — the primary MIPRO targets.

---

**Q33. How much headroom did the baseline leave, and was that a surprise?**

Headroom was ~0.13 (0.867 → 1.0), **less than the 0.30+ hoped for**. Haiku was unexpectedly strong on textbook-shaped specs. This is worth naming honestly: the eval set is a set of clean, well-known coding problems (clamp, palindrome, LRU cache), and Haiku handles those well. A more adversarial eval distribution would have left more room — and is exactly the kind of "the eval was too easy" limitation a senior candidate flags first.

---

## Section 6: MIPROv2 Compilation

**Q34. Walk through the MIPRO compile configuration.**

`optimize_planner.py` runs `MIPROv2.compile` with explicit budget guards (NOT defaults): `num_trials=10`, `num_candidates=6`, `max_bootstrapped_demos=4`, `max_labeled_demos=0` (no labeled gold plans), `minibatch_size=len(train)` (full train each pass), `auto=None` (disables MIPRO's auto-budget heuristic so we set the budget ourselves), `init_temperature=1.0`. Target LM: Haiku. Metric: `composite_plan_score` (the judge).

---

**Q35. Explain the stratified train/val split. Why not a random shuffle or file order?**

The split is committed to source as `TRAIN_IDS`/`VAL_IDS` constants — reproducible, not shuffled, not file-order. **Train (6):** 2 easy + 3 medium + 1 hard (`topological_sort`, the easier hard one). **Val (4):** 1 easy + 1 medium + 2 hard (`rate_limiter`, `event_emitter`). File-order would have put 3 easy + 3 medium in train and 3 hard in val — different difficulty distributions, so the benchmark would conflate optimization gains with distribution shift. Stratifying keeps the difficulty mix similar and reserves the two hardest specs as truly novel held-out patterns MIPRO must generalize to.

---

**Q36. Why is `valset=trainset` passed to compile? Isn't that wrong?**

It's deliberate. `MIPROv2.compile` requires an internal validation set during optimization. If we passed our real held-out 4 as the valset, MIPRO would *see* them during compilation and they'd no longer be held-out — the benchmark would be contaminated. Passing `valset=trainset` means MIPRO validates against train (may slightly overfit train), but the held-out 4 stay TRULY UNSEEN. The post-compile benchmark on those 4 is then an honest generalization measurement. It's a methodology guard, not a mistake.

---

**Q37. What was the MIPRO train result?**

Train baseline **87.5 → optimized 90.28 (+2.78pp)** on the LLM-as-judge metric. Wall clock 173.5s (~3 min, much faster than the estimated 25–45 min), ~$0.40–0.60. MIPRO genuinely improved the train score.

---

**Q38. The compile finished in 3 minutes vs an estimated 25–45. Why? Isn't fast suspicious?**

Faster than estimated because Anthropic rate limits *accelerated* the run in a perverse way: rate-limited trials returned the 0.5 baseline-on-failure quickly instead of doing full judge round-trips, and DSPy's disk cache short-circuited repeated (signature, input) pairs. It's not suspiciously fast in the "it didn't do the work" sense — the best score (90.28) came from a clean, un-rate-limited trial. But the speed is partly an artifact of degraded trials, which is why the rate-limit noise is disclosed rather than hidden.

---

**Q39. How did rate limits affect the compile, and how is that handled honestly?**

Anthropic's limits on `claude-haiku-4-5` (50K input tokens/min, 50 req/min) affected **5 of 13 trials**. Affected trials returned 0.5 baseline-on-failure for 1–2 specs each, producing artificial dips in the trial curve (56.94, 69.44, 73.61, 48.61). This is disclosed in `mipro_run.json` and rendered honestly in the optimization curve in the HTML report — the dips are visible, not smoothed. The best score of 90.28 came from a rate-limit-clean trial, and best-trial-so-far selection mitigates the noise.

---

**Q40. Why is caching left ON during MIPRO, and what's the risk?**

ON so MIPRO doesn't re-bill identical (signature, input) pairs across trials — it cuts spend ~5×. The risk it introduces: in the *benchmark* stage, cached optimized-variant trials 2–3 are cache hits, so their reported std dev reflects mostly the baseline's fresh-LM variance, not true optimized-variant variance. This is disclosed in the report. `JUDGE_CACHE_BUST` exists to force rescoring when the rubric changes (not within a single run).

---

## Section 7: The Held-Out Benchmark & The Negative Result

**Q41. Describe the held-out benchmark design.**

`benchmark_compare.py`: 4 held-out specs × 3 trials × 2 variants (baseline Haiku vs MIPRO-optimized Haiku) = 24 planner + 24 judge calls, scored by the judge composite, with mean+std per (variant, spec). 3 trials per cell so variance bars can be shown — a single-trial delta isn't defensible in an interview. 1.5s sleep between calls keeps it under rate limits.

---

**Q42. What was the headline held-out result?**

| Spec | Difficulty | Baseline | Optimized | Δ |
|---|---|---|---|---|
| `easy/typescript/chunk` | easy | 0.92 | 0.75 | **−0.17** |
| `medium/javascript/groupBy` | medium | 1.00 | 0.83 | **−0.17** |
| `hard/python/rate_limiter` | hard | 0.67 | 0.83 | **+0.17** |
| `hard/typescript/event_emitter` | hard | 0.83 | 0.83 | 0.00 |
| **Mean** | | **0.854** | **0.813** | **−0.042** |

MIPRO **regressed on held-out** despite improving train +2.78pp.

---

**Q43. What is the *shape* of the regression, and why is the shape the finding?**

MIPRO fixed the hardest spec (`rate_limiter` +0.17) but degraded the easy and medium specs by the same magnitude (−0.17 each). The optimized prompt learned a **more verbose decomposition pattern** — right for hard specs, wrong for simple ones. The shape is the finding because it diagnoses *why* the mean regressed: not random noise, but a systematic trade where the optimizer chased the gradient where headroom existed (hard specs) and learned a pattern that mis-serves the rest of the distribution.

---

**Q44. What does the regression argue for architecturally?**

Task-class-specific optimization, not one-size-fits-all prompt compilation. A single optimized prompt is a compromise across a distribution with different needs. The production answer is multi-prompt routing: route between a hand-written prompt for simple specs and an MIPRO-compiled prompt for hard ones, based on a task-complexity classifier. This is the same argument as Day-7 RouterBench (route gate variants by task), applied one layer down at the prompt.

---

**Q45. What was the ship criterion, and when was it set?**

Set in advance (Day 8, before seeing any result, to avoid post-hoc rationalization): ship the optimized prompt to CodeOrch's `agents/planner.py` **only if held-out delta is positive AND variance across 3 runs is < 0.05**. Pre-committing the criterion is what makes the decision defensible either way.

---

**Q46. What was the ship decision and why?**

Held-out delta −0.042 is negative → **fails the criterion → the optimized prompt does NOT ship** (ADR-2). CodeOrch's hand-written Planner prompt stays live. The MIPRO artifact stays at `optimized_programs/planner_haiku_v1.json` as methodology evidence, not a deployment.

---

**Q47. Why is a negative result the strongest finding, not a failure?**

Because it demonstrates discipline in both directions on real data. Day-7 RouterBench said "switch the gate, the data demands it" → switched. Day-9 EvoAgent said "don't ship this prompt, the data forbids it" → didn't ship. A candidate who only ever ships wins hasn't proven they'll stop when the data says stop — which is the more dangerous failure in production. The project identity rule is explicit: the negative result is a portfolio feature, documented honestly, not a bug to hide.

---

**Q48. The rejected alternative was "ship anyway, cite the train gain." Why reject it?**

Train gain with held-out regression is textbook overfit — the model memorized the train distribution and lost generalization. Shipping on train gain alone would violate the pre-committed criterion and put a worse prompt into production for the easy/medium majority of traffic to win on the hard minority. It's precisely the mistake the held-out benchmark exists to catch.

---

## Section 8: The Dual-Langfuse-Project Architecture (ADR-1)

**Q49. Why two separate Langfuse projects instead of one?**

EvoAgent reads CodeOrch's traces and writes its own. Initially both shared one project — quick, but it conflated dashboards: the Reflector's classification calls inflated CodeOrch's cost/latency averages, and MIPRO's hundreds of trial spans would drown CodeOrch's real production runs. The fix (ADR-1): **codeorch project** (production traces being optimized) + **evoagent project** (the optimizer's own traces). The pattern is "observability of observability" — the optimizer's telemetry lives in its own project, isolated from the system it observes.

---

**Q50. How is the read/write separation wired?**

`.env` carries two key-pairs: `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` (writes to evoagent's own project) and `CODEORCH_LANGFUSE_PUBLIC_KEY` / `CODEORCH_LANGFUSE_SECRET_KEY` (reads from CodeOrch's project). The Reflector's `_client()` reads via one set; EvoAgent's optimizer traces write via the other.

---

**Q51. What are the costs of the two-project split?**

Two key-pairs to manage, and `.env` is never committed (identity rule). Plus the Reflector must load CodeOrch's client/models via the `importlib` shim to dodge the `agents.*` collision. The benefits — clean dashboards, no trace-volume drowning, a defensible "meta-tooling separation" story — outweigh the config overhead for a portfolio system.

---

## Section 9: Reuse, Deployment & Ops

**Q52. What does EvoAgent reuse from CodeOrch, and why not duplicate?**

`agents/anthropic_client.py` (`call_model`) and `agents/models.py` (`ROUTING`) via the importlib shim; `evals/promptfoo.yaml` read directly; the Langfuse + Anthropic env keys (`.env` is a copy of CodeOrch's). Reuse over duplication keeps a single source of truth: the routing table, client behavior, and eval distribution stay identical to production, so the comparison stays honest.

---

**Q53. How is EvoAgent run? Is there a deployment?**

It's a set of local CLI scripts run in sequence — `run_reflector.py`, `baseline_planner.py`, `optimize_planner.py`, `benchmark_compare.py` — not a deployed service. That's deliberate: EvoAgent is an *offline* optimization/analysis tool, not a request-serving system. It runs against CodeOrch's traces on demand and produces artifacts (`reports/*.json`, the compiled program, the HTML). There's no Dockerfile or infra because there's no always-on component — a genuine "when NOT to deploy a service" call.

---

**Q54. What evidence artifacts are committed to the repo, and why?**

`reports/reflector.json`, `reflector_day9.json`, `baseline_planner.json`, `baseline_judge_haiku.json`, `mipro_run.json`, `benchmark_compare.json`, and the compiled `optimized_programs/planner_haiku_v1.json`. They're tracked so a reader opening the repo sees the *actual* Reflector proposals, the *actual* baseline scores, and the *actual* negative delta — not just the code that would produce them. The `reports/*.html` pattern is gitignored because it regenerates fresh each run.

---

**Q55. How was the repo published, and what was the one infra snag?**

Published to `github.com/iamr1ddl3/evoagent` via HTTPS remote + `gh auth setup-git`, not SSH — the SSH push failed because no SSH key was registered for the account on that machine. Rather than fight an SSH-key dance mid-sprint, both repos switched to HTTPS and `gh` supplies credentials transparently. A pragmatic 15-day-sprint call; SSH is a later polish task if it matters.

---

## Section 10: Testing

**Q56. What's tested, and what deliberately isn't?**

`tests/day8_smoke.py` — 5 unit tests with **no LLM calls**. They cover the deterministic pieces: Pydantic validators (task count 1–5, complexity enum), the `_parse_agent_and_class` heuristic, the grouping. The LLM-dependent behavior (judge scores, MIPRO compile) is deliberately *not* unit-tested — it's non-deterministic and expensive; that behavior is validated by the live verification runs and the committed report artifacts instead. Testing the deterministic seams with fast no-LLM tests is the right coverage line for this system.

---

**Q57. How would you unit-test the LLM-dependent parts if you had to?**

Record-replay: capture real judge/Reflector responses once, store them as fixtures, and replay them so the deterministic post-processing (quartile snapping, composite mean, JSON parsing, `_meta` attachment) is tested against known inputs without live calls. That isolates *my* logic from the model's stochasticity. The judge's *quality* still needs live eval — you can't unit-test whether a 0.75 is "right," only that the pipeline computes it correctly.

---

## Section 11: Cost & Performance

**Q58. What was the total Day-9 cost and time?**

| Phase | Spend | Wall clock |
|---|---|---|
| Haiku baseline (10 specs) | ~$0.05 | 84s |
| MIPRO compile (10 trials, rate-limited) | ~$0.50 | 173s |
| Held-out benchmark (24 calls) | ~$0.20 | ~75s |
| Reflector re-run | ~$0.02 | 24s |
| **Total** | **~$0.77** | **~6 min compute** |

Well under the $10 budget cap. Most of the day's wall-clock was 4–5 hours of design/code/debug, not compute.

---

**Q59. Where would cost blow up if this ran continuously?**

The judge. Every MIPRO trial scores every train spec with a Sonnet judge call, and a held-out benchmark adds 24 judge calls per run. At production scale (re-optimizing many prompts, larger eval sets, more trials), the Sonnet judge dominates spend. Caching helps for repeated (spec, plan) pairs, but a fresh optimization over a big eval set is O(trials × specs) judge calls. The cost lever is judge-call count, which is why `num_trials` and eval-set size are the budget knobs.

---

## Section 12: The Reflector Re-Run & Judge Variance

**Q60. What did the Day-9 Reflector re-run test, and what did it find?**

Re-ran with `--since 2d` after Day-7's production-gate swap, to check whether the verdict-only gate introduced new failure modes. Result: **same 4 failure modes, same 7 observations** as Day 8 — the swap introduced no new error patterns. Caveat: this proves "no new failures," not "fewer failures" — proving reduction needs new CodeOrch traffic, which we hadn't run.

---

**Q61. The re-run's failure-class labels changed between runs. What does that tell you?**

`BadRequestError` → `json-format`, `ValueError` → `AgentFailure` — same underlying observations, more semantic clustering on the second pass. This is **judge variance**: Sonnet's classification isn't fully deterministic across runs. It's a real finding — even meta-level analysis has variance you have to design around. The mitigation on the roadmap is exemplar-anchored failure-class labels for deterministic cross-run classification.

---

## Section 13: Known Limitations & Debt

**Q62. What are the honest known limits of this project?**

(1) The held-out benchmark is tiny (4 specs) — directionally informative, high variance; you'd want 30+ before treating individual deltas as definitive. (2) MIPRO is rate-limit-affected on the free tier; production needs paid-tier quota. (3) The Reflector classifies from a single source project; multi-project generalization needs domain-specific taxonomies. (4) Single-prompt MIPRO is sensitive to task-class overfit (the Day-9 finding) — multi-prompt routing is the likely correct shape. (5) The judge shares a model class with the plans it grades (correlated blind spots). (6) DSPy caching narrows the variance estimate in the benchmark.

---

**Q63. If the held-out set is only 4 specs, how much do you trust −0.042?**

Not much as a precise magnitude — with n=4 specs × 3 (cached) trials, the mean's confidence interval is wide. But the *direction* and the *per-spec shape* are what's defensible: two specs regressed −0.17, one improved +0.17, one flat. That's a coherent, non-random pattern (task-class overfit), not a wash. The honest statement is "the sign and the shape are the finding; the exact −0.042 is under-powered and I'd expand the set before quoting it as precise."

---

**Q64. What's the single most important debt to fix first?**

The multi-prompt routing layer — it's the direct answer to the Day-9 finding. The negative result proved a single compiled prompt can't serve a mixed-difficulty distribution. Routing between the hand-written prompt (simple specs) and the MIPRO-compiled prompt (hard specs) would let you keep the +0.17 on hard specs without paying the −0.17 on easy/medium. Everything else (bigger eval set, deterministic labels, observability) is downstream of proving that routing shape works.

---

## Section 14: Technical Decisions (ADRs)

**Q65. Summarize ADR-1.**

ADR-1: two separate Langfuse projects (read codeorch, write evoagent). Accepted. Rejected alternative: single shared project (dashboard conflation, trace-volume drowning). Generalized to L2 as the "langfuse-dual-project-pattern." Consequence: "observability of observability" as a clean architectural talking point.

---

**Q66. Summarize ADR-2.**

ADR-2: do NOT ship the MIPRO-compiled prompt. Accepted. The Day-9 negative result. Held-out −0.042 fails the pre-committed criterion. Rejected alternatives: ship anyway citing train gain (overfit), or hide the negative result (violates identity rules). Generalized to L2 as the "dspy-overfitting-finding." The regression shape argues for task-class-specific optimization.

---

**Q67. What's the meta-decision behind both ADRs?**

Pre-commit the criterion, then let the data decide — in both directions. Both ADRs are instances of the same discipline: define "good" in advance (separation of telemetry; positive held-out delta), measure honestly, and act on the measurement even when it's inconvenient (managing two key-pairs; not shipping a prompt you built). The value isn't the specific decisions — it's that they're defensible because the criterion preceded the result.

---

## Section 15: Synthesis

**Q68. If you had one more week, what would you build first and why?**

The task-complexity router. It converts the Day-9 negative result into a shippable win: a lightweight classifier (or even the existing `complexity` field) routes each spec to either the hand-written prompt or the MIPRO-compiled prompt. That captures the +0.17 on hard specs while avoiding the −0.17 on the rest — the exact asymmetry the benchmark exposed. It's the smallest change that turns "don't ship" into "ship, conditionally."

---

**Q69. What's the one architectural insight this project produced?**

Monolithic optimization loses to routed optimization when the input distribution varies. EvoAgent proved it at the prompt layer (a single compiled prompt over-fits to one difficulty class), and Day-7 RouterBench proved the same at the routing layer (a single gate config over-fits to one task type). Same philosophy, two layers: optimize *per class*, then route — don't compile one artifact to rule them all.

---

**Q70. What's the 90-second summary of EvoAgent?**

"EvoAgent is a DSPy self-improvement layer for CodeOrch. It reads CodeOrch's Langfuse failure traces, classifies failure modes with a Reflector agent, and compiles a candidate Planner prompt with MIPROv2 against a deliberately anti-biased LLM-as-judge metric — model-name-blind, quartile-snapped, anchored at 0.5. I demoted the target to Haiku to create optimization headroom, split the eval set stratified-by-difficulty with the held-out 4 truly unseen, and set the ship criterion in advance: positive held-out delta and variance under 0.05. MIPRO improved train +2.78pp but *regressed* held-out −0.042 — it fixed the hardest spec by learning a verbose decomposition that mis-served the easy ones. So per my pre-committed gate, I did NOT ship the prompt. That negative result is the strongest finding: it argues for task-class-specific prompt routing over one-size-fits-all compilation, and it demonstrates the discipline of stopping when the data says stop."

---

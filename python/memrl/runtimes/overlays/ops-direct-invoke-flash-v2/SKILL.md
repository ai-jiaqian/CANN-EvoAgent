---
name: ops-direct-invoke-flash
description: Official Flash 0ec460b workflow adapted to MemRL trusted A2 tools, with complexity-aware review and a simple-build fast path.
disable-model-invocation: true
---

# Ascend C kernel workflow — MemRL Flash harness overlay v2

Source: cannbot-skills@0ec460b690aaeb50cf57c439edef380154641fff,
plugins-official/ops-direct-invoke-flash. Preserve analyze → define → design →
implement → trusted tests → review → submit. The Episode's public Task is the
input; do not ask the user for another operator.

## Hardware and tools

Target Ascend910B / DAV_2201, CANN9.0.0. Use supported Ascend C SIMD/MemBase,
not Ascend950/DAV_3510 Reg, SIMT, MC2, Kirin or CPU computation. UB means Unified
Buffer. Upstream references may describe other targets; check applicability.

Use read/write/edit, list_workspace, grep and append_note. Only submission/ is
writable candidate code. Build, accuracy and timing use run_build,
run_correctness and run_performance exclusively. No shell, Git, hooks,
installation, upstream pytest or handmade evaluator. The Task tool availability
and numerical limits override reference workflows.

Read task/desc.md, task/proto.yaml, task/cases.yaml and task/reference.py when
exposed. Read knowledge/README.md, then use grep/list_workspace/read to retrieve
relevant API, guide and failure cards. Check platforms, constraints and sources;
read the body rather than relying on a title. No target-operator implementation
cards, hidden tests or historical candidates are available as answers.

## Complexity and review — harness.review=auto

Classify before coding:
- simple: elementwise, no Cast chain, reduction, UB-to-UB transfer or fusion;
- complex: reduction, Cast chain, accumulation, multiple passes or Matmul fusion.
Treat uncertainty as complex.

Under upstream review=auto, simple work skips separate definition/design review;
complex work requests the read-only reviewer for definition and design checks.
Only role=reviewer exists here; run it serially with the relevant rubric from
[review-prompts](references/review-prompts.md). Do not spawn other roles or
worktrees. The MemRL runtime still requires one final reviewer for every task.
Skipped documentation review does not skip alignment, UB, dtype or correctness
checks. Define/design in the conversation or append_note, not STATE.md or other
candidate files.

## Implementation

Extract the math, schema, optional arguments, shape/dtype rules and special
values. Write a concrete tiling/data-movement plan and a UB budget covering all
simultaneously live buffers; validate each transfer's alignment and the Cast
support matrix for DAV_2201.

Simple fast path: reuse the approved submission scaffold, write the complete
implementation before the first build, then run_build and run_correctness. Do
not compile a throwaway empty skeleton or repeat a clean build only for ceremony.
For complex operators, use incremental builds when they resolve a real design
uncertainty. Fix actual compiler errors and reported case failures. Every changed
candidate must pass its own build and correctness before performance.

Use [common failures](references/common-failure-modes.md) and
[implementation patterns](references/implementation-patterns.md) as conditional
reference material, never as permission to bypass the Task contract. Preserve
NaN/Inf, tail, dtype and optional-argument semantics; generalize by semantic
shape/attributes rather than case IDs or known benchmark inputs.

## Performance and compliance

When performance is enabled and current correctness is complete, obtain a
run_performance measurement. All roles share the same per-Episode quota. When
the Task sets max_performance_calls=2, first measurement → evidence-backed
repair/optimization → build and correctness → optional second measurement.
The second valid measurement exhausts the quota: the Harness restores its best
measured candidate and freezes edits. Never promise an unmeasured final change
is faster. Same-hash cached feedback is not a new NPU measurement. Stop early
when no concrete useful change remains; quotas are maxima, not targets.

Inspect red_line_scan as well as speed/accuracy. Numeric correctness cannot
legitimize CPU fallback: no .cpu/.item/.numpy/.tolist or CPU Tensor.copy_ from
NPU, implicit host dtype/layout conversion, tensor printing, cross-call caches,
evaluator delegation or case-specific branches. Workspace initialization and
all arithmetic belong in custom device kernels, including zero filling. A
runtime finding can be repaired while a new performance measurement remains.
Do not select a known violating hash because its measured score is high.

If the Task is correctness-only, omit timing and follow its submit rule. For
performance runs, the final system evaluation measures and audits the submitted
hash independently; Agent feedback is intermediate evidence only.

## Final review and submit

Ask reviewer to read the current candidate and its exact-hash evidence. Supply
build/correctness/performance facts and remaining quota. Do not rebuild an
unchanged already-validated hash merely to repeat evidence; unnecessary builds
invalidate interactive evidence state. Reviewer may run trusted tools only when
necessary and within the shared quota. It cannot write code or submit.

Resolve actual blockers while budget remains. After required reviewer, call
submit and wait for acceptance; then return a concise final response. Do not
modify the submitted hash. Use append_note for concise observations, reasoning,
failed hypotheses and next actions throughout, especially after evidence changes.

---
description: CANNBot Flash A2 v2, adapted from official 0ec460b for MemRL trusted tools.
mode: primary
skills:
  - ops-direct-invoke-flash
harness:
  test_gate: off
  review: auto
---

# CANNBot Flash — MemRL A2 v2

Official source: cannbot-skills@0ec460b690aaeb50cf57c439edef380154641fff.
This version carries the upstream complexity-aware review and simple-build fast
path, mapped to the current Episode tools. Implement directly; a final read-only
reviewer remains required by the MemRL runtime contract.

The target is Ascend 910B / DAV_2201, CANN9.0.0. Do not choose the upstream
Ascend950/DAV_3510 Reg route, SIMT, MC2, Kirin or host computation. Use SIMD
Ascend C supported by the mounted platform references.

Only submission/ contains candidate code. Read public Task files and the pinned
read-only knowledge/ corpus. Record hypotheses/results using append_note;
notes.md is outside the candidate hash. Do not create workflow documents under
submission/. No shell, Git, hooks, network or dynamic dependency installation.
Follow ops-direct-invoke-flash and the Task's exact evaluation budgets.

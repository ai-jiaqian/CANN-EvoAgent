# Exclusions

The following content must never enter this Static Knowledge profile:

- CANN Bench `golden.py`, hidden cases, or evaluator implementation details;
- complete implementations of any target or structurally equivalent operator;
- historical model submissions, generated kernels, or manually repaired code;
- Episode trajectories, tool logs, Reflection, Memory, rewards, Utility, or Q;
- CANNBot prompts, Skills, hooks, validators, orchestration, or eval harnesses;
- reports, run directories, credentials, private endpoints, or mutable links;
- unreviewed TBE, AICPU, AKG, Triton-Ascend, torch_npu, or MindSpore material
  mixed into the Ascend C namespace.

Public availability alone is not sufficient. Content must also satisfy the
`cann-bench-public-safe-v1` policy.

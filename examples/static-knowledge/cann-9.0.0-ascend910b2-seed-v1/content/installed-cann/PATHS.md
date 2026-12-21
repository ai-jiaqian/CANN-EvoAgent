# Installed CANN evidence paths

The 2026-07-30 read-only audit used this installation root:

`/data/cann_bench/ascend/cann-9.0.0`

Evidence classes under that root included:

- `aarch64-linux/ascend_toolkit_install.info` for toolkit version;
- `aarch64-linux/ascend_ops_install.info` for the 910B ops version;
- `aarch64-linux/data/platform_config/Ascend910B2.ini` for SoC metadata;
- `aarch64-linux/ascendc/include/` for device-side declarations;
- `aarch64-linux/include/ascendc/` for host and integrated headers.

These paths are provenance only. The Agent cannot access them directly in a
formal Episode. Approved excerpts or verification results must be frozen into a
future content snapshot before they become Agent-readable knowledge.

# Installed-toolkit facts

Evidence level: header-observed during the 2026-07-30 read-only audit. These are
not Episode-derived experiences.

1. Ascend910B2 selects the `dav-c220` device architecture and
   `__NPU_ARCH__ == 2201` in the audited CANN 9.0.0 installation.
2. A symbol appearing in a documentation index or a different architecture's
   header branch does not prove availability on 2201.
3. In the audited headers, `AscendC::Neg` declarations found for newer
   architecture guards did not provide a 2201 branch. Code targeting 910B2
   must therefore use a verified 2201-supported formulation rather than assume
   `Neg` exists.
4. API admission should follow this evidence order: exact 9.0.0 documentation,
   9.0.0 header and architecture guard, minimal compile, then target-device
   boundary/numerical execution.

This seed does not include the underlying proprietary header text. Before a
formal production freeze, rerun the read-only header/compile checks and attach
their hashes as a new snapshot rather than editing this one in place.

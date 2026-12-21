#!/usr/bin/env python3
"""Materialize the pinned CANNBot A2 resource profile from local checkouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from memrl.runtimes.pi_resources import load_pi_resource_profile, materialize_pi_resource_bundle


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--cannbot-checkout", type=Path, required=True)
    parser.add_argument("--asc-devkit-checkout", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    manifest = materialize_pi_resource_bundle(
        load_pi_resource_profile(args.profile),
        cannbot_checkout=args.cannbot_checkout,
        asc_devkit_checkout=args.asc_devkit_checkout,
        destination=args.destination,
    )
    print(
        json.dumps(
            {
                "profile_id": manifest.profile_id,
                "resource_ref": manifest.resource_ref,
                "tree_sha256": manifest.tree_sha256,
                "file_count": len(manifest.files),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

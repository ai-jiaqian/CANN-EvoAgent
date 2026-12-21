#!/usr/bin/env python3
"""Remove the previous candidate wheel from one acquired evaluator lane."""

from __future__ import annotations

import argparse
import json
import shutil
import sysconfig
from pathlib import Path


def reset_candidate_install(*, lane_dir: Path, purelib: Path) -> dict[str, object]:
    lane_dir = lane_dir.resolve(strict=True)
    purelib = purelib.resolve(strict=True)
    if purelib != lane_dir and lane_dir not in purelib.parents:
        raise ValueError(f"candidate site-packages escapes lane: {purelib}")

    removed: list[str] = []
    for pattern in ("cann_bench", "cann_bench-*.dist-info", "cann_bench.libs"):
        for path in sorted(purelib.glob(pattern)):
            resolved = path.resolve(strict=False)
            if resolved != purelib and purelib not in resolved.parents:
                raise ValueError(f"candidate install path escapes site-packages: {path}")
            relative = str(path.relative_to(purelib))
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
            removed.append(relative)
    return {
        "schema_version": 1,
        "lane_dir": str(lane_dir),
        "purelib": str(purelib),
        "removed": removed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    payload = reset_candidate_install(
        lane_dir=args.lane_dir,
        purelib=Path(sysconfig.get_paths()["purelib"]),
    )
    args.report.write_text(json.dumps(payload, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

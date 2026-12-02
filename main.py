"""Entry point for the 2D Gust-Aware Drone Battery Planner."""

from __future__ import annotations

import argparse
from typing import Optional

from src.ui.dashboard import DroneDashboard


def main(max_frames: Optional[int] = None) -> None:
    app = DroneDashboard(max_frames=max_frames)
    app.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="2D Gust-Aware Drone Battery Planner")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame limit (useful for smoke testing)",
    )
    args = parser.parse_args()
    main(max_frames=args.max_frames)

"""Run the new system from a source checkout without installation."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cardio_mechanism_system.cli import main
from cardio_mechanism_system.io import configure_logger


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        configure_logger().error("run_failed error=%s", error)
        raise SystemExit(1) from error

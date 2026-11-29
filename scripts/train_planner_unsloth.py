"""Train the BvoJa TypeScript planner using the main_planner_finetune Unsloth recipe."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lifemate.train_planner import main


if __name__ == "__main__":
    raise SystemExit(main())

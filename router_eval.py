"""Command line entrypoint for Financial RAG Router Eval."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from router_eval.runner import parse_args, run_eval  # noqa: E402


if __name__ == "__main__":
    args = parse_args()
    run_eval(
        config_path=args.config,
        test_path=args.test,
        output_dir=args.output,
    )

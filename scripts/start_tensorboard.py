import argparse
import time
import webbrowser
from pathlib import Path

from tensorboard import program


ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", type=Path, default=ROOT / "runs")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args()


def main(args):
    if not args.logdir.exists():
        raise FileNotFoundError(
            f"No TensorBoard runs found at {args.logdir}. Start a model-training command first."
        )
    dashboard = program.TensorBoard()
    dashboard.configure(
        argv=[None, "--logdir", str(args.logdir), "--host", args.host, "--port", str(args.port)]
    )
    url = dashboard.launch()
    print(f"TensorBoard dashboard: {url}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main(parse_args())

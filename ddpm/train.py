import os
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
for path in (SCRIPT_DIR, REPO_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from config import build_args_from_config, load_config, parse_args
from trainer import train_ddpm


def main():
    cli_args = parse_args()
    cfg = load_config(cli_args.config)
    args = build_args_from_config(cfg)
    train_ddpm(args, cfg)


if __name__ == "__main__":
    main()


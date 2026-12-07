import argparse
import logging
import os
import sys
from pathlib import Path

import uvicorn


def _config_path(argv: list[str]) -> Path | None:
    """Use an explicit config, then the shipped configuration in a checkout."""

    parser = argparse.ArgumentParser(description="Start the Vidu S3 Director.")
    parser.add_argument(
        "-c",
        "--config",
        help="configuration path (defaults to configs/director/example.yaml in a checkout)",
    )
    chosen = parser.parse_args(argv).config or os.environ.get("DIRECTOR_CONFIG", "").strip()
    if chosen:
        return Path(chosen)
    default = Path(__file__).resolve().parents[1] / "configs/director/example.yaml"
    return default if default.is_file() else None


def main(argv: list[str] | None = None) -> None:
    from .service.config_file import ConfigError, apply_config_file

    path = _config_path(sys.argv[1:] if argv is None else argv)
    if path is not None:
        try:
            applied, problems = apply_config_file(path)
        except ConfigError as exc:
            raise SystemExit(f"config error: {exc}") from exc
        print(f"config: {path} ({len(applied)} settings applied)", flush=True)
        for problem in problems:
            print(f"config warning: {problem}", flush=True)
    from .service.session_factory import configured_browser_message_max_bytes

    logging.basicConfig(
        level=os.environ.get("DIRECTOR_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    uvicorn.run(
        "director.service.serve:app",
        host=os.environ.get("DIRECTOR_HOST", "127.0.0.1"),
        port=int(os.environ.get("DIRECTOR_PORT", "8000")),
        ssl_keyfile=os.environ.get("DIRECTOR_SSL_KEYFILE") or None,
        ssl_certfile=os.environ.get("DIRECTOR_SSL_CERTFILE") or None,
        ws_max_size=configured_browser_message_max_bytes(),
    )


if __name__ == "__main__":
    main()

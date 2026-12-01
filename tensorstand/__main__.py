import argparse
import logging
from logging.config import dictConfig

import uvicorn

from .config import ConfigurationError, Settings
from .main import create_app
from .request_logging import logging_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Tensorstand AI gateway.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    try:
        settings = Settings.from_environment()
    except ConfigurationError as exc:
        dictConfig(logging_config("INFO"))
        logging.getLogger("tensorstand").error(
            "Invalid configuration",
            extra={"event": "startup_failed", "reason": str(exc)},
        )
        raise SystemExit(1) from None

    uvicorn.run(
        create_app(settings),
        host=args.host,
        port=args.port,
        access_log=False,
        lifespan="on",
        log_config=logging_config(settings.log_level),
    )


if __name__ == "__main__":
    main()

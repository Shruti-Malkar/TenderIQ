import logging
from pathlib import Path
from logging.handlers import RotatingFileHandler

# Project root:
# tender-document-qa/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Store logs in tender-document-qa/backend/logs/
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FORMAT = (
    "%(asctime)s | %(levelname)s | "
    "%(name)s | %(message)s"
)

formatter = logging.Formatter(LOG_FORMAT)

# General application log: maximum 5 MB per file.
app_handler = RotatingFileHandler(
    LOG_DIR / "app.log",
    maxBytes=5 * 1024 * 1024,
    backupCount=3,
    encoding="utf-8",
)
app_handler.setFormatter(formatter)

# Error log.
error_handler = RotatingFileHandler(
    LOG_DIR / "error.log",
    maxBytes=5 * 1024 * 1024,
    backupCount=3,
    encoding="utf-8",
)
error_handler.setLevel(logging.ERROR)
error_handler.setFormatter(formatter)

# Configure the application logger.
logger = logging.getLogger("tenderiq")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    logger.addHandler(app_handler)
    logger.addHandler(error_handler)
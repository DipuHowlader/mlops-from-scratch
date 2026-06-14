import logging
import sys

from pathlib import Path
from datetime import datetime

def get_logger(
    name: str,
    level: int = logging.INFO,
    log_to_file: bool = True
) -> logging.Logger:
    """
    create and configure a logger.


    ARGS:
        name (str): The name of the logger.
        level (int): The logging level (e.g., logging.INFO, logging.DEBUG).
        log_to_file (bool): Whether to log to a file or not.
    returns:
        configured logger instance.
    usage:
        from src.utils.logger import get_logger
        logger = get_logger(__name__)
        logger.info("training started.") 
        logger.error("failed to load data.")
    """
    logger = logging.getLogger(name)

    if logger.hasHandlers:
        return logger

    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt = '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt = '%Y-%m-%d %H:%M:%S'
    )

    # console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console.handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_to_file:
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        log_file = log_dir / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger
"""
Logging utility for structured logging across the pipeline.

Provides:
- Centralized logger configuration
- File and console output
- Performance timing utilities
- Metrics tracking
"""

import logging
import time
from pathlib import Path
from typing import Any, Callable, Optional
from logging.handlers import RotatingFileHandler

from src.config.settings import Config


class LoggerSetup:
    """Configure and manage logging for the pipeline."""

    _logger_instance = None
    _start_times = {}

    @classmethod
    def get_logger(cls, name: str = "PipeLine") -> logging.Logger:
        """
        Get or create a logger instance.

        Args:
            name (str): Logger name.

        Returns:
            logging.Logger: Configured logger instance.
        """
        if cls._logger_instance is not None:
            return logging.getLogger(name)

        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)

        # Remove existing handlers to avoid duplicates
        if logger.hasHandlers():
            logger.handlers.clear()

        # Create formatter
        formatter = logging.Formatter(
            Config.LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"
        )

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler with rotation
        log_file = Config.LOGS_DIR / "pipeline.log"
        file_handler = RotatingFileHandler(
            log_file, maxBytes=10 * 1024 * 1024, backupCount=5
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        cls._logger_instance = logger
        return logger

    @classmethod
    def log_time(
        cls, section: str, logger: logging.Logger
    ) -> Callable:
        """
        Decorator to log execution time of functions.

        Args:
            section (str): Name of the section being timed.
            logger (logging.Logger): Logger instance.

        Returns:
            Callable: Decorated function.
        """

        def decorator(func: Callable) -> Callable:
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                start = time.time()
                logger.info(f"Starting: {section}")

                try:
                    result = func(*args, **kwargs)
                    elapsed = time.time() - start
                    logger.info(
                        f"Completed: {section} in {elapsed:.2f} seconds"
                    )
                    cls._record_metric(section, elapsed)
                    return result
                except Exception as e:
                    elapsed = time.time() - start
                    logger.error(
                        f"Failed: {section} after {elapsed:.2f} seconds: {str(e)}"
                    )
                    raise

            return wrapper

        return decorator

    @classmethod
    def start_timer(cls, key: str) -> None:
        """
        Start a timer for a specific operation.

        Args:
            key (str): Unique identifier for the operation.
        """
        cls._start_times[key] = time.time()

    @classmethod
    def end_timer(
        cls, key: str, logger: logging.Logger, operation: str = ""
    ) -> float:
        """
        End a timer and log the elapsed time.

        Args:
            key (str): Unique identifier for the operation.
            logger (logging.Logger): Logger instance.
            operation (str): Description of the operation.

        Returns:
            float: Elapsed time in seconds.

        Raises:
            KeyError: If timer was not started.
        """
        if key not in cls._start_times:
            raise KeyError(f"Timer '{key}' was not started")

        elapsed = time.time() - cls._start_times[key]
        description = f"{operation}" if operation else key
        logger.info(f"{description} took {elapsed:.2f} seconds")
        cls._record_metric(description, elapsed)
        del cls._start_times[key]

        return elapsed

    @classmethod
    def _record_metric(cls, section: str, elapsed: float) -> None:
        """
        Record runtime metrics to file.

        Args:
            section (str): Section name.
            elapsed (float): Elapsed time in seconds.
        """
        if not Config.SAVE_RUNTIME_METRICS:
            return

        try:
            with open(Config.METRICS_FILE, "a") as f:
                f.write(f"{section}: {elapsed:.2f}s\n")
        except Exception as e:
            # Silently fail if metrics cannot be saved
            pass

    @classmethod
    def reset_metrics_file(cls) -> None:
        """Reset the runtime metrics file."""
        try:
            Config.METRICS_FILE.write_text("")
        except Exception:
            pass


def get_logger(name: str = "PipeLine") -> logging.Logger:
    """
    Convenience function to get a logger.

    Args:
        name (str): Logger name.

    Returns:
        logging.Logger: Configured logger instance.
    """
    return LoggerSetup.get_logger(name)


if __name__ == "__main__":
    logger = get_logger("TestLogger")
    logger.debug("Debug message")
    logger.info("Info message")
    logger.warning("Warning message")
    logger.error("Error message")

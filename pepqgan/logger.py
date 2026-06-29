from __future__ import annotations

import atexit
import json
import logging
import os
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Protocol

import torch
import torch.distributed as dist

__all__ = [
    "LogLevel",
    "Logger",
    "MetricValue",
    "configure",
    "debug",
    "dump_kvs",
    "error",
    "get_logger",
    "info",
    "log",
    "log_hparams",
    "log_kv",
    "log_kv_mean",
    "warn",
]

MetricValue = float | torch.Tensor


class LogLevel(IntEnum):
    DEBUG = 10
    INFO = 20
    WARN = 30
    ERROR = 40
    DISABLED = 50


@dataclass(frozen=True)
class LogRecord:
    level: LogLevel
    message: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class MetricRecord:
    value: MetricValue
    count: MetricValue = 1
    timestamp: float = field(default_factory=time.time)

    def to_float_pair(self) -> tuple[float, float]:
        """Convert to (value, count) float tuple for aggregation."""
        val = float(self.value.item()) if isinstance(self.value, torch.Tensor) else float(self.value)
        cnt = float(self.count.item()) if isinstance(self.count, torch.Tensor) else float(self.count)
        return val, cnt


class Formatter(Protocol):
    def format_message(self, record: LogRecord) -> str: ...
    def format_metrics(self, metrics: dict[str, float], timestamp: float = None) -> str: ...


class Writer(Protocol):
    def write(self, content: str) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class Handler:
    """Simple synchronous handler that processes log records and metrics."""

    def __init__(self, formatter: Formatter, writer: Writer):
        self.formatter = formatter
        self.writer = writer
        self._closed = False

    def handle_message(self, record: LogRecord) -> None:
        if self._closed:
            return
        try:
            content = self.formatter.format_message(record)
            self.writer.write(content)
            self.writer.flush()
        except Exception as e:
            print(f"Logger error: {e}", file=sys.stderr)

    def handle_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if self._closed:
            return
        try:
            if step is not None:
                metrics = {**metrics, "step": step}
            record = LogRecord(level=LogLevel.INFO, message="")
            content = self.formatter.format_metrics(metrics, record.timestamp)
            self.writer.write(content)
            self.writer.flush()
        except Exception as e:
            print(f"Logger error: {e}", file=sys.stderr)

    def close(self) -> None:
        if not self._closed:
            try:
                self.writer.flush()
                self.writer.close()
            except Exception:
                pass
            self._closed = True

    def __enter__(self) -> Handler:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class HumanFormatter:
    def __init__(self, num_columns: int = 3):
        self.num_columns = num_columns

    def format_message(self, record: LogRecord) -> str:
        level_name = record.level.name
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(record.timestamp))
        return f"[{timestamp}] [{level_name}] {record.message}\n"

    def format_metrics(self, metrics: dict[str, float], timestamp: float = None) -> str:
        if not metrics:
            return ""

        ts = timestamp if timestamp is not None else time.time()
        timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))

        key2str = {
            self._truncate(k): self._truncate(f"{v:<8.3g}" if isinstance(v, float) else str(v))
            for k, v in metrics.items()
        }

        formatted_str = "\n".join(self._format_table(key2str, self.num_columns))
        return f"[{timestamp_str}] Metrics:\n{formatted_str}\n"

    @staticmethod
    def _truncate(s, max_len=30):
        return s[: max_len - 3] + "..." if len(s) > max_len else s

    @staticmethod
    def _format_table(kvs, n_columns=3):
        if not kvs:
            return []

        key_width = max(len(k) for k in kvs)
        val_width = max(len(v) for v in kvs.values())
        items = sorted(kvs.items(), key=lambda x: x[0].lower())
        n_rows = (len(items) + n_columns - 1) // n_columns
        items += [("", "")] * (n_rows * n_columns - len(items))

        lines = []
        for i in range(n_rows):
            row_entries = []
            for k, v in items[i::n_rows]:
                if k or v:
                    row_entries.append(f" {k.ljust(key_width)} : {v.ljust(val_width)} |")
                else:
                    row_entries.append(f"{' ' * (key_width + val_width + 5)}|")
            lines.append("|" + "".join(row_entries))

        border = "-" * len(lines[0])
        return [border] + lines + [border]


class JSONFormatter:
    def format_message(self, record: LogRecord) -> str:
        return ""  # JSON is metrics-only

    def format_metrics(self, metrics: dict[str, float], timestamp: float = None) -> str:
        data = {"timestamp": timestamp or time.time(), "type": "metrics", **metrics}
        return json.dumps(data, sort_keys=True) + "\n"


class CSVFormatter:
    def __init__(self, fixed_schema: list[str] = None):
        self.fixed_schema = fixed_schema or []
        self.headers_written = False

    def format_message(self, record: LogRecord) -> str:
        return ""  # CSV is metrics-only

    def format_metrics(self, metrics: dict[str, float], timestamp: float = None) -> str:
        if not metrics:
            return ""

        if timestamp is not None:
            metrics = {**metrics, "timestamp": timestamp}

        if self.fixed_schema:
            sorted_keys = self.fixed_schema
        else:
            sorted_keys = sorted(metrics.keys())

        values = [str(metrics.get(k, "")) for k in sorted_keys]

        result = ""
        if not self.headers_written:
            result += ",".join(sorted_keys) + "\n"
            self.headers_written = True

        result += ",".join(values) + "\n"
        return result


class TensorBoardFormatter:
    def __init__(self, writer):
        self.writer = writer
        self.step = 0
        self.hparams_logged = False

    def format_message(self, record: LogRecord) -> str:
        return ""  # TensorBoard is metrics-only

    def format_metrics(self, metrics: dict[str, float], timestamp: float = None) -> str:
        if self.writer:
            step = metrics.get("step", self.step)
            for key, value in metrics.items():
                if key != "step":
                    self.writer.add_scalar(key, value, step)
            # Only increment internal step if no explicit step was provided
            if "step" not in metrics:
                self.step = step + 1
        return ""

    def add_hparams(self, hparam_dict: dict, metric_dict: dict, step: int | None = None) -> None:
        if self.writer and not self.hparams_logged:
            self.writer.add_hparams(hparam_dict, metric_dict, global_step=step)
            self.hparams_logged = True


class FileWriter:
    def __init__(self, path: Path, mode: str = "w"):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, mode, encoding="utf-8")

    def write(self, content: str) -> None:
        self.file.write(content)

    def flush(self) -> None:
        self.file.flush()

    def close(self) -> None:
        if hasattr(self, "file") and self.file:
            self.file.close()


class StreamWriter:
    def __init__(self, stream=sys.stdout):
        self.stream = stream

    def write(self, content: str) -> None:
        self.stream.write(content)

    def flush(self) -> None:
        self.stream.flush()

    def close(self) -> None:
        pass  # Don't close stdout/stderr


class TensorBoardWriter:
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(str(log_dir))
        except ImportError:
            print("Warning: TensorBoard not available", file=sys.stderr)

    def write(self, content: str) -> None:
        # TensorBoard writes are handled in the formatter
        pass

    def flush(self) -> None:
        if self.writer:
            self.writer.flush()

    def close(self) -> None:
        if self.writer:
            self.writer.close()


@dataclass
class LoggerConfig:
    level: LogLevel = LogLevel.INFO
    enable_distributed: bool = True


class MetricStore:
    """Efficient storage for metrics that keeps tensors on GPU until aggregation."""

    def __init__(self):
        self.simple_metrics: dict[str, MetricRecord] = {}
        self.running_sums: dict[str, MetricValue] = {}
        self.running_counts: dict[str, MetricValue] = {}
        self._lock = threading.Lock()

    def log_value(self, key: str, value: MetricValue) -> None:
        """Log a single value."""
        with self._lock:
            with torch.no_grad():
                if isinstance(value, torch.Tensor):
                    value = value.detach()
                self.simple_metrics[key] = MetricRecord(value=value)

    def log_mean(self, key: str, value: MetricValue, count: MetricValue = 1) -> None:
        """Log a value with count for running mean calculation."""
        with self._lock:
            with torch.no_grad():
                if isinstance(value, torch.Tensor):
                    value = value.detach()
                if isinstance(count, torch.Tensor):
                    count = count.detach()

                # Handle device/dtype mismatches
                if isinstance(value, torch.Tensor) and isinstance(count, torch.Tensor):
                    if value.device != count.device or value.dtype != count.dtype:
                        count = count.to(device=value.device, dtype=value.dtype)
                elif isinstance(value, torch.Tensor) and not isinstance(count, torch.Tensor):
                    count = torch.tensor(count, device=value.device, dtype=value.dtype)

                weighted_value = value * count

                if key in self.running_sums:
                    self.running_sums[key] = self.running_sums[key] + weighted_value
                    self.running_counts[key] = self.running_counts[key] + count
                else:
                    self.running_sums[key] = weighted_value
                    self.running_counts[key] = count

    def get_aggregated_metrics(self) -> dict[str, tuple[float, float]]:
        """Return all metrics as (value, count) tuples in float format."""
        with self._lock:
            result = {}

            # Simple metrics (count = 1)
            for key, record in self.simple_metrics.items():
                val, cnt = record.to_float_pair()
                result[key] = (val, cnt)

            # Running averages
            for key in self.running_sums:
                sum_val = self.running_sums[key]
                count_val = self.running_counts[key]

                sum_float = float(sum_val.item()) if isinstance(sum_val, torch.Tensor) else float(sum_val)
                count_float = float(count_val.item()) if isinstance(count_val, torch.Tensor) else float(count_val)

                result[key] = (sum_float, count_float)

            return result

    def clear(self) -> None:
        """Clear all stored metrics."""
        with self._lock:
            self.simple_metrics.clear()
            self.running_sums.clear()
            self.running_counts.clear()


class Logger:
    """Main logger class with clean separation of concerns."""

    def __init__(self, handlers: list[Handler], config: LoggerConfig = None):
        self.handlers = handlers
        self.config = config or LoggerConfig()
        self.metrics = MetricStore()
        self._closed = False

    def log(self, message: str, level: LogLevel = LogLevel.INFO) -> None:
        """Log a message at the specified level."""
        if self._closed or level < self.config.level:
            return

        record = LogRecord(level=level, message=message)
        for handler in self.handlers:
            try:
                handler.handle_message(record)
            except Exception as e:
                print(f"Handler error: {e}", file=sys.stderr)

    def log_kv(self, key: str, value: MetricValue) -> None:
        """Log a key-value metric."""
        if self._closed:
            return
        self.metrics.log_value(key, value)

    def log_kv_mean(self, key: str, value: MetricValue, count: MetricValue = 1) -> None:
        """Log a metric with count for running average calculation."""
        if self._closed:
            return
        self.metrics.log_mean(key, value, count)

    def dump_kvs(self, step: int | None = None) -> None:
        """Aggregate and output all stored metrics."""
        if self._closed:
            return

        local_metrics = self.metrics.get_aggregated_metrics()

        if self.config.enable_distributed and dist.is_initialized():
            aggregated = self._distributed_aggregate(local_metrics)
        else:
            # Convert (sum, count) to averages
            aggregated = {
                key: (sum_val / count if count > 0 else 0.0) for key, (sum_val, count) in local_metrics.items()
            }

        # Add step to metrics if provided
        if step is not None:
            aggregated["step"] = step

        # Only output if we have metrics or are rank 0
        if aggregated or (dist.is_initialized() and dist.get_rank() == 0):
            # Send to all handlers
            for handler in self.handlers:
                try:
                    handler.handle_metrics(aggregated, step)
                except Exception as e:
                    print(f"Handler error: {e}", file=sys.stderr)

        # Clear metrics
        self.metrics.clear()

    def log_hparams(self, hparam_dict: dict, metric_dict: dict = None, step: int | None = None) -> None:
        """Log hyperparameters to TensorBoard."""
        if self._closed:
            return

        metric_dict = metric_dict or {}
        for handler in self.handlers:
            if hasattr(handler.formatter, "add_hparams"):
                try:
                    handler.formatter.add_hparams(hparam_dict, metric_dict, step)
                except Exception as e:
                    print(f"Handler hparams error: {e}", file=sys.stderr)

    def _distributed_aggregate(self, local_metrics: dict[str, tuple[float, float]]) -> dict[str, float]:
        """Aggregate metrics across distributed processes."""
        world_size = dist.get_world_size()
        rank = dist.get_rank()

        # Gather all metrics to rank 0
        all_metrics = [None] * world_size
        try:
            dist.gather_object(local_metrics, all_metrics if rank == 0 else None, dst=0)
        except Exception as e:
            print(f"Distributed gather failed: {e}", file=sys.stderr)
            return {}

        # Aggregate on rank 0
        if rank == 0:
            aggregated = defaultdict(lambda: [0.0, 0.0])  # [sum, count]
            for rank_metrics in all_metrics:
                if rank_metrics is None:
                    continue
                for key, (sum_val, count) in rank_metrics.items():
                    aggregated[key][0] += sum_val
                    aggregated[key][1] += count

            # Convert to averages
            result = {
                key: (total_sum / total_count if total_count > 0 else 0.0)
                for key, (total_sum, total_count) in aggregated.items()
            }
        else:
            result = {}

        # Synchronize all processes
        try:
            dist.barrier()
        except Exception as e:
            print(f"Distributed barrier failed: {e}", file=sys.stderr)

        return result

    def close(self) -> None:
        """Close the logger and all handlers."""
        if not self._closed:
            for handler in self.handlers:
                try:
                    handler.close()
                except Exception as e:
                    print(f"Handler close error: {e}", file=sys.stderr)
            self._closed = True

    def __enter__(self) -> Logger:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


_global_logger: Logger | None = None


def configure(
    output_dir: str | Path,
    formats: list[str] | None = None,
    config: LoggerConfig | None = None,
    log_suffix: str = "",
    redirect_stdlib: bool = True,
) -> Logger:
    """Configure and return a logger with the specified formats."""
    global _global_logger

    if formats is None:
        default_formats = os.getenv("ORCA_LOGGING_FORMATS", "console,log,csv,tensorboard")
        formats = [f.strip() for f in default_formats.split(",")]

    output_path = Path(output_dir)
    config = config or LoggerConfig()

    # Handle distributed setup
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank != 0:
        log_suffix = f"{log_suffix}-rank{rank:03d}"

    handlers = []

    for fmt in formats:
        handler = _create_handler(fmt, output_path, log_suffix)
        if handler:
            handlers.append(handler)

    if not handlers:
        # Fallback to console if no handlers created
        formatter = HumanFormatter()
        writer = StreamWriter(sys.stdout)
        handler = Handler(formatter, writer)
        handlers.append(handler)

    if _global_logger:
        _global_logger.close()

    _global_logger = Logger(handlers, config)

    if redirect_stdlib:
        configure_stdlib_redirect()

    # Register shutdown hook
    atexit.register(_shutdown_logger)

    return _global_logger


def _create_handler(fmt: str, output_dir: Path, suffix: str) -> Handler | None:
    """Create a handler for the specified format."""
    try:
        if fmt == "console" or fmt == "stdout":
            formatter = HumanFormatter()
            writer = StreamWriter(sys.stdout)
        elif fmt == "log" or fmt == "textfile":
            formatter = HumanFormatter()
            writer = FileWriter(output_dir / f"log{suffix}.txt")
        elif fmt == "json":
            formatter = JSONFormatter()
            writer = FileWriter(output_dir / f"progress{suffix}.json")
        elif fmt == "csv":
            formatter = CSVFormatter()
            writer = FileWriter(output_dir / f"progress{suffix}.csv")
        elif fmt == "tensorboard":
            tb_writer = TensorBoardWriter(output_dir / f"tensorboard{suffix}")
            if tb_writer.writer is None:
                return None
            formatter = TensorBoardFormatter(tb_writer.writer)
            writer = tb_writer
        else:
            print(f"Unknown format: {fmt}", file=sys.stderr)
            return None

        return Handler(formatter, writer)

    except Exception as e:
        print(f"Failed to create {fmt} handler: {e}", file=sys.stderr)
        return None


class LoggingRedirectHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        level_map = {
            logging.DEBUG: LogLevel.DEBUG,
            logging.INFO: LogLevel.INFO,
            logging.WARNING: LogLevel.WARN,
            logging.ERROR: LogLevel.ERROR,
            logging.CRITICAL: LogLevel.ERROR,
        }
        level = level_map.get(record.levelno, LogLevel.INFO)
        get_logger().log(msg, level)


def configure_stdlib_redirect():
    """Redirect Python's standard logging to our custom logger."""
    root_logger = logging.getLogger()
    if not any(isinstance(h, LoggingRedirectHandler) for h in root_logger.handlers):
        handler = LoggingRedirectHandler()
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.DEBUG)


def _shutdown_logger():
    """Shutdown the global logger."""
    global _global_logger
    if _global_logger:
        _global_logger.close()


def get_logger() -> Logger:
    """Get the global logger instance."""
    global _global_logger
    if _global_logger is None:
        # Create a default console logger
        configure("./logs", ["console"])
    return _global_logger


def log(message: str, level: LogLevel = LogLevel.INFO) -> None:
    get_logger().log(message, level)


def debug(message: str) -> None:
    log(message, LogLevel.DEBUG)


def info(message: str) -> None:
    log(message, LogLevel.INFO)


def warn(message: str) -> None:
    log(message, LogLevel.WARN)


def error(message: str) -> None:
    log(message, LogLevel.ERROR)


def log_kv(key: str, value: MetricValue) -> None:
    get_logger().log_kv(key, value)


def log_kv_mean(key: str, value: MetricValue, count: MetricValue = 1) -> None:
    get_logger().log_kv_mean(key, value, count)


def dump_kvs(step: int | None = None) -> None:
    get_logger().dump_kvs(step)


def log_hparams(hparam_dict: dict, metric_dict: dict = None, step: int | None = None) -> None:
    get_logger().log_hparams(hparam_dict, metric_dict, step)

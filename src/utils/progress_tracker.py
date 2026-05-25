"""
Progress tracking and checkpointing system.

Enables resumable pipeline execution by saving/loading progress checkpoints.
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from threading import RLock
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class ProgressTracker:
    """Track pipeline execution progress with checkpointing."""

    def __init__(self, checkpoint_file: Path):
        """Initialize progress tracker.
        
        Args:
            checkpoint_file: Path to checkpoint file
        """
        self.checkpoint_file = checkpoint_file
        self.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self.progress = self._load_checkpoint()

    def _load_checkpoint(self) -> Dict[str, Any]:
        """Load existing checkpoint if available."""
        if self.checkpoint_file.exists():
            try:
                with open(self.checkpoint_file, 'r') as f:
                    data = json.load(f)
                logger.info(f"Loaded checkpoint from {self.checkpoint_file}")
                return data
            except Exception as e:
                logger.warning(f"Failed to load checkpoint: {e}")
                return self._init_progress()
        else:
            return self._init_progress()

    @staticmethod
    def _init_progress() -> Dict[str, Any]:
        """Initialize empty progress structure."""
        return {
            "started_at": None,
            "phases": {
                "ingestion": {"status": "pending", "timestamp": None, "details": {}},
                "feature_engineering": {"status": "pending", "timestamp": None, "details": {}},
                "data_processing": {"status": "pending", "timestamp": None, "details": {}},
                "training": {"status": "pending", "timestamp": None, "details": {}},
                "evaluation": {"status": "pending", "timestamp": None, "details": {}},
            },
            "runtime_metrics": {},
        }

    def start_pipeline(self) -> None:
        """Mark pipeline as started."""
        with self._lock:
            if not self.progress["started_at"]:
                self.progress["started_at"] = datetime.now().isoformat()
                self.save()

    def start_phase(self, phase_name: str) -> None:
        """Mark phase as in progress."""
        with self._lock:
            if phase_name in self.progress["phases"]:
                self.progress["phases"][phase_name]["status"] = "in_progress"
                self.progress["phases"][phase_name]["timestamp"] = datetime.now().isoformat()
                self.save()
                logger.info(f"Started phase: {phase_name}")

    def complete_phase(self, phase_name: str, details: Optional[Dict] = None) -> None:
        """Mark phase as completed."""
        with self._lock:
            if phase_name in self.progress["phases"]:
                self.progress["phases"][phase_name]["status"] = "completed"
                self.progress["phases"][phase_name]["timestamp"] = datetime.now().isoformat()
                # Clear any stale failure payload before attaching completion details.
                self.progress["phases"][phase_name]["details"] = {}
                if details:
                    self.progress["phases"][phase_name]["details"].update(details)
                self.save()
                logger.info(f"Completed phase: {phase_name}")

    def fail_phase(self, phase_name: str, error: str) -> None:
        """Mark phase as failed."""
        with self._lock:
            if phase_name in self.progress["phases"]:
                self.progress["phases"][phase_name]["status"] = "failed"
                self.progress["phases"][phase_name]["details"]["error"] = error
                self.save()
                logger.error(f"Failed phase: {phase_name}: {error}")

    def is_phase_completed(self, phase_name: str) -> bool:
        """Check if phase is completed."""
        with self._lock:
            if phase_name in self.progress["phases"]:
                return self.progress["phases"][phase_name]["status"] == "completed"
            return False

    def get_phase_status(self, phase_name: str) -> str:
        """Get phase status."""
        with self._lock:
            if phase_name in self.progress["phases"]:
                return self.progress["phases"][phase_name]["status"]
            return "unknown"

    def get_in_progress_phase(self) -> Optional[str]:
        """Get the currently running phase name, if any."""
        with self._lock:
            for phase_name, phase_data in self.progress["phases"].items():
                if phase_data["status"] == "in_progress":
                    return phase_name
        return None

    def get_completion_percentage(self) -> float:
        """Compute coarse-grained pipeline completion percentage."""
        with self._lock:
            phases = self.progress["phases"]
            total = len(phases)
            if total == 0:
                return 0.0

            completed = 0
            running = 0
            for phase_data in phases.values():
                status = phase_data["status"]
                if status == "completed":
                    completed += 1
                elif status == "in_progress":
                    running += 1

            # Give half weight to currently running phase for smoother progress updates.
            progress_units = completed + (0.5 if running > 0 else 0.0)
            return (progress_units / total) * 100.0

    def get_phase_elapsed_seconds(self, phase_name: str) -> Optional[float]:
        """Get elapsed seconds for a phase based on its timestamp."""
        with self._lock:
            phase_data = self.progress["phases"].get(phase_name)
            if not phase_data:
                return None
            ts = phase_data.get("timestamp")
            if not ts:
                return None
            try:
                started_at = datetime.fromisoformat(ts)
                return max(0.0, (datetime.now() - started_at).total_seconds())
            except Exception:
                return None

    def add_metric(self, metric_name: str, value: Any) -> None:
        """Add runtime metric."""
        with self._lock:
            self.progress["runtime_metrics"][metric_name] = value
            self.save()

    def save(self) -> None:
        """Save progress to file."""
        try:
            with open(self.checkpoint_file, 'w') as f:
                json.dump(self.progress, f, indent=2, default=str)
            logger.debug(f"Progress saved to {self.checkpoint_file}")
        except Exception as e:
            logger.error(f"Failed to save progress: {e}")

    def get_summary(self) -> str:
        """Get progress summary."""
        summary = "PIPELINE PROGRESS\n" + "=" * 50 + "\n"
        for phase_name, phase_data in self.progress["phases"].items():
            status = phase_data["status"]
            if status == "completed":
                symbol = "[DONE]"
            elif status == "in_progress":
                symbol = "[RUNNING]"
            elif status == "failed":
                symbol = "[FAILED]"
            else:
                symbol = "[PENDING]"
            summary += f"{symbol} {phase_name:<25} {status}\n"
        return summary

    def print_summary(self) -> None:
        """Print progress summary."""
        print(self.get_summary())


# Global checkpoint handler
CHECKPOINT_FILE = None


def get_checkpoint_file(project_root: Path) -> Path:
    """Get checkpoint file path."""
    return project_root / "logs" / "pipeline_progress.json"


def setup_checkpoint(project_root: Path) -> ProgressTracker:
    """Setup global checkpoint tracker."""
    global CHECKPOINT_FILE
    checkpoint_file = get_checkpoint_file(project_root)
    CHECKPOINT_FILE = checkpoint_file
    return ProgressTracker(checkpoint_file)

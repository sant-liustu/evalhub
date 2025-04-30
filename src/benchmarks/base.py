import hashlib
import json
import os
import math
import numpy as np
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional

from src.inference.utils import GenerationConfig, GenerationResult
from src.utils.logger import logger

DEFAULT_GENERATION_CONFIG = GenerationConfig()


@dataclass
class Task:
    r"""Base class for all tasks."""

    task_id: str
    prompt: str
    sys_prompt: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        r"""Ensure prompt ends with newline."""
        if not self.prompt.endswith("\n"):
            self.prompt += "\n"
        if not self.sys_prompt:
            self.sys_prompt = None


@dataclass
class GroundTruth:
    r"""Ground truth for a task."""

    task_id: str
    answer: str


class Dataset(ABC):
    r"""Base class for all datasets."""

    name: ClassVar[str] = ""

    def __init__(
        self,
        name: Optional[str] = None,
        meta_data: Optional[Dict[str, Any]] = None,
        reload: bool = False,
    ):
        self.name = name or self.__class__.name
        self.tasks: Dict[str, Task] = {}
        self.groundtruth: Dict[str, GroundTruth] = {}
        self.config = DEFAULT_GENERATION_CONFIG
        self.task_config: Dict[str, Any] = {}
        self.meta_data: Dict[str, Any] = meta_data or {}
        self.cache_dir = Path(
            os.environ.get("EVALHUB_CACHE_DIR", Path.home() / ".cache" / "evalhub")
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # if not self.load_cache() or reload:
        #     self.load_tasks()
        #     self.save_cache()

    @property
    def system_prompt(self) -> Optional[str]:
        r"""Get system prompt for the dataset."""
        return None

    def load_cache(self) -> bool:
        r"""Load cached results for a task."""
        hash_key = hashlib.md5(json.dumps(self.meta_data).encode()).hexdigest()
        tasks_cache = self.cache_dir / f"{self.name}-{hash_key}-tasks.pkl"
        groundtruth_cache = self.cache_dir / f"{self.name}-{hash_key}-groundtruth.pkl"
        if tasks_cache.exists() and groundtruth_cache.exists():
            with open(tasks_cache, "rb") as f:
                self.tasks = pickle.load(f)
            with open(groundtruth_cache, "rb") as f:
                self.groundtruth = pickle.load(f)
            logger.info(f"Loaded cached results for {self.name} from {self.cache_dir}")
            return True
        return False

    def save_cache(self) -> None:
        r"""Save results to cache."""
        hash_key = hashlib.md5(json.dumps(self.meta_data).encode()).hexdigest()
        tasks_cache = self.cache_dir / f"{self.name}-{hash_key}-tasks.pkl"
        groundtruth_cache = self.cache_dir / f"{self.name}-{hash_key}-groundtruth.pkl"
        with open(tasks_cache, "wb") as f:
            pickle.dump(self.tasks, f)
        with open(groundtruth_cache, "wb") as f:
            pickle.dump(self.groundtruth, f)
        logger.info(f"Saved cached results for {self.name} to {self.cache_dir}")

    @abstractmethod
    def load_tasks(self):
        r"""Load tasks from the dataset.

        This method should be implemented by derived classes to load their specific tasks.
        """
        raise NotImplementedError("Subclass must implement load_tasks method")

    @abstractmethod
    def format_prompt(self, task: dict) -> str:
        r"""Format the prompt for a specific task.

        Args:
            task: The task to format the prompt for

        Returns:
            Formatted prompt string

        This method should be implemented by derived classes to format prompts
        according to their specific requirements.

        """
        raise NotImplementedError("Subclass must implement format_prompt method")

    @abstractmethod
    def save(self, results: List[GenerationResult]):
        r"""Save results to a file."""
        raise NotImplementedError("Subclass must implement save method")

    def __len__(self) -> int:
        r"""Get number of tasks in the dataset."""
        return len(self.tasks)

    def __getitem__(self, idx: int) -> Task:
        r"""Get task by index."""
        return list(self.tasks.values())[idx]

    def get_by_task_id(self, task_id: str) -> Optional[Task]:
        r"""Get a task by its task_id with O(1) complexity."""
        return self.tasks.get(task_id)

    @property
    def task_ids(self) -> List[str]:
        r"""Get all task IDs."""
        return list(self.tasks.keys())

    def add_task(self, task: Task):
        r"""Add a task to the dataset."""
        self.tasks[task.task_id] = task

    def add_groundtruth(self, groundtruth: GroundTruth):
        r"""Add a groundtruth to the dataset."""
        self.groundtruth[groundtruth.task_id] = groundtruth

    def pass_at_k(self, n_samples: int, n_correct: int) -> float:
        r"""Calculate pass rate at k."""
        def _pass_at_k(n, c, k):
            """
            :param n: total number of samples
            :param c: number of correct samples
            :param k: k in pass@$k$
            """
            if n - c < k:
                return 1.0
            return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))
        
        passk_scores = {}
        if n_samples <= 0:
            return passk_scores
        k = n_samples
        is_power_of_2 = n_samples == 2 ** (int(math.log2(n_samples)))
        while k > 0:
            # calculate pass @ k
            pass_k = _pass_at_k(n_samples, n_correct, k)
            passk_scores[f"{k=}"] = pass_k
            # corner case: when N is not a power of 2
            if not is_power_of_2 and k == n_samples:
                k = 2 ** (int(math.log2(n_samples)))
            else:
                k = k // 2
        return passk_scores
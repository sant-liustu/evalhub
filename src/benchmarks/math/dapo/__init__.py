from typing import Any, Dict

from datasets import load_dataset, load_from_disk

from src.benchmarks.base import GroundTruth, Task
from src.benchmarks.config import DATASET_HUB
from src.benchmarks.math.base import MathDataset

DAPO_SAMPLE_CONFIG = {
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 16384,
}

DAPO_TASK_CONFIG = {
    "data_path": "",
    "split": "train"
}


class DAPODataset(MathDataset):
    """Dataset class for DAPO problems."""

    def __init__(self, name: str = "dapo"):
        super().__init__(name)
        for key, value in DAPO_SAMPLE_CONFIG.items():
            self.config[key] = value
        self.task_config = DAPO_TASK_CONFIG

    def load_tasks(self):
        r"""Load tasks from DAPO dataset."""
        split = self.task_config["split"]
        dataset = load_from_disk(self.task_config["data_path"])[split]
        if "begin" in self.task_config and "end" in self.task_config:
            begin = max(0, self.task_config["begin"])
            end = min(len(dataset), self.task_config["end"])
            dataset = dataset.select(range(begin, end))

        self.task_dict = {}
        for i, item in enumerate(dataset):
            task_id = f"{self.name}/{split}/{item['task_order']}"
            prompt = self.format_prompt(item["question"].strip())
            answer = item["ground_truth"]
            self.task_dict[task_id] = {
                "prompt": prompt,
                "groundtruth": answer,
            }

            task = Task(
                task_id=task_id,
                prompt=prompt,
            )
            groundtruth = GroundTruth(
                task_id=task_id,
                answer=answer,
            )
            self.add_task(task)
            self.add_groundtruth(groundtruth)

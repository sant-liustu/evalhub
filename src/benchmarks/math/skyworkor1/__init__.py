from typing import Any, Dict

from datasets import load_dataset, load_from_disk
import pandas as pd

from src.benchmarks.base import GroundTruth, Task
from src.benchmarks.config import DATASET_HUB
from src.benchmarks.math.base import MathDataset

SkyworkOR1_SAMPLE_CONFIG = {
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 32768,
}

SkyworkOR1_TASK_CONFIG = {
    "data_path": "",
}


class SkyworkOR1Dataset(MathDataset):
    """Dataset class for SkyworkOR1 problems."""

    def __init__(self, name: str = "SkyworkOR1"):
        super().__init__(name)
        for key, value in SkyworkOR1_SAMPLE_CONFIG.items():
            self.config[key] = value
        self.task_config = SkyworkOR1_TASK_CONFIG

    def load_tasks(self):
        r"""Load tasks from SkyworkOR1 dataset."""
        dataset = pd.read_parquet(self.task_config["data_path"])
        if "begin" in self.task_config and "end" in self.task_config:
            begin = max(0, self.task_config["begin"])
            end = min(len(dataset), self.task_config["end"])
            dataset = dataset[begin:end]

        self.task_dict = {}
        for i, item in dataset.iterrows():
            task_id = f"{self.name}/{item['extra_info']['index']}"
            prompt = self.format_prompt(item['prompt'][0]['content'].strip())
            answer = item['reward_model']['ground_truth'][1:-1]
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

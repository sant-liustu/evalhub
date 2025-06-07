from typing import Any, Dict

from datasets import load_dataset, concatenate_datasets

from src.benchmarks.base import GroundTruth, Task
from src.benchmarks.config import DATASET_HUB
from src.benchmarks.math.base import MathDataset

Olympiad_CONFIG = {
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 16384,
}

Olympiad_TASK_CONFIG = {
    "split": "train",
    "subsets": ["OE_TO_maths_en_COMP"]
}


class OlympiadBenchDataset(MathDataset):
    """Dataset class for Olympiad problems."""

    def __init__(self, name: str = "OlympiadBench"):
        super().__init__(name)
        for key, value in Olympiad_CONFIG.items():
            self.config[key] = value
        for key, value in Olympiad_TASK_CONFIG.items():
            self.task_config[key] = value

    def load_tasks(self):
        r"""Load tasks from Olympiad dataset."""
        split = self.task_config["split"]
        subsets = self.task_config["subsets"]
        sub_datasets = []
        for s in subsets:
            sub_datasets.append(load_dataset(DATASET_HUB[self.name], s, split=split))
        dataset = concatenate_datasets(sub_datasets)

        self.task_dict = {}
        for _, item in enumerate(dataset):
            task_id = f"{self.name}/{split}/{item['id']}"
            prompt = self.format_prompt(item["question"].strip())
            answer = item["final_answer"][0].strip()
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

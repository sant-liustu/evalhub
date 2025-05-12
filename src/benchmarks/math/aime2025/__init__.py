from typing import Any, Dict

from datasets import load_dataset, concatenate_datasets

from src.benchmarks.base import GroundTruth, Task
from src.benchmarks.config import DATASET_HUB
from src.benchmarks.math.base import MathDataset

AIME2025_CONFIG = {
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 16384,
}

AIME2025_TASK_CONFIG = {
    "split": "test",
    "subsets": ["AIME2025-I", "AIME2025-II"]
}


class AIME2025Dataset(MathDataset):
    """Dataset class for AIME2025 problems."""

    def __init__(self, name: str = "aime2025"):
        super().__init__(name)
        for key, value in AIME2025_CONFIG.items():
            self.config[key] = value
        for key, value in AIME2025_TASK_CONFIG.items():
            self.task_config[key] = value

    def load_tasks(self):
        r"""Load tasks from AIME2025 dataset."""
        split = self.task_config["split"]
        subsets = self.task_config["subsets"]
        sub_datasets = []
        for s in subsets:
            sub_datasets.append(load_dataset(DATASET_HUB[self.name], s, split=split))
        dataset = concatenate_datasets(sub_datasets)
        
        self.task_dict = {}
        for i, item in enumerate(dataset):
            task_id = f"{self.name}/{split}/{i}"
            prompt = self.format_prompt(item)
            answer = item["answer"]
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

    def format_prompt(self, item: Dict[str, Any]) -> str:
        r"""Format the prompt for AIME2025 task."""
        question = item["question"].strip()
        instruction_following = (
            "Let's think step by step and output the final answer within \\boxed{}."
        )

        question += " " + instruction_following
        return question

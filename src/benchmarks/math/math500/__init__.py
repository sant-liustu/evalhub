from typing import Any, Dict

from datasets import load_dataset

from src.benchmarks.base import GroundTruth, Task
from src.benchmarks.config import DATASET_HUB
from src.benchmarks.math.base import MathDataset

MATH500_CONFIG = {
    "temperature": 0.0,
    "top_p": 0.95,
    "max_tokens": 2048,
}

MATH500_TASK_CONFIG = {
    "split": "test",
}


class Math500Dataset(MathDataset):
    """Dataset class for Math500 problems."""

    def __init__(self, name: str = "math500"):
        super().__init__(name)
        for key, value in MATH500_CONFIG.items():
            self.config[key] = value
        for key, value in MATH500_TASK_CONFIG.items():
            self.task_config[key] = value

    def load_tasks(self):
        r"""Load tasks from Math500 dataset."""
        split = self.task_config["split"]
        dataset = load_dataset(DATASET_HUB[self.name], split=split)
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
        r"""Format the prompt for Math500 task."""
        question = item["problem"].strip()
        instruction_following = (
            "Let's think step by step and output the final answer within \\boxed{}."
        )

        question += " " + instruction_following
        return question

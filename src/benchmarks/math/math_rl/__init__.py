from typing import Any, Dict

from datasets import load_dataset, load_from_disk

from src.benchmarks.base import GroundTruth, Task
from src.benchmarks.config import DATASET_HUB
from src.benchmarks.math.base import MathDataset

MATH_RL_SAMPLE_CONFIG = {
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 2048,
}

MATH_RL_TASK_CONFIG = {
    "data_path": "",
    "begin": 0,
    "end": 1000
}


class MathRLDataset(MathDataset):
    """Dataset class for MathRL problems."""

    def __init__(self, name: str = "math_rl"):
        super().__init__(name)
        for key, value in MATH_RL_SAMPLE_CONFIG.items():
            self.config[key] = value
        self.task_config = MATH_RL_TASK_CONFIG

    def load_tasks(self):
        r"""Load tasks from MathRL dataset."""
        dataset = load_from_disk(self.task_config["data_path"])
        if "begin" in self.task_config and "end" in self.task_config:
            dataset = dataset.select(range(self.task_config["begin"], self.task_config["end"]))
        for i, item in enumerate(dataset):
            task_id = f"{item['data_source']}/{item['split']}/{item['index']}"
            task = Task(
                task_id=task_id,
                prompt=self.format_prompt(item),
            )
            groundtruth = GroundTruth(
                task_id=task_id,
                answer=item["reward_model"]["ground_truth"],
            )
            self.add_task(task)
            self.add_groundtruth(groundtruth)

    def format_prompt(self, item: Dict[str, Any]) -> str:
        r"""Format the prompt for MathRL task."""
        return item['prompt'][0]['content']

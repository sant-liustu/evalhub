from typing import Any, Dict

from datasets import load_dataset, load_from_disk

from src.benchmarks.base import GroundTruth, Task
from src.benchmarks.config import DATASET_HUB
from src.benchmarks.math.base import MathDataset

Math24o_SAMPLE_CONFIG = {
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 16384,
}

Math24o_TASK_CONFIG = {
    "data_path": "/data/Blob_CentCA/datasets/public/Math24o-21",
    "split": "test"
}


class Math24oDataset(MathDataset):
    """Dataset class for Math24o problems."""

    def __init__(self, name: str = "Math24o"):
        super().__init__(name)
        for key, value in Math24o_SAMPLE_CONFIG.items():
            self.config[key] = value
        self.task_config = Math24o_TASK_CONFIG

    def load_tasks(self):
        r"""Load tasks from Math24o dataset."""
        split = self.task_config["split"]
        dataset = load_from_disk(self.task_config["data_path"])[split]

        self.task_dict = {}
        for i, item in enumerate(dataset):
            task_id = f"{self.name}/{split}/{item['extra_info']['index']}"
            prompt = self.format_prompt(item)
            answer = item["reward_model"]["ground_truth"]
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
        r"""Format the prompt for Math24o task."""
        question = item["prompt"][0]['content'].strip()
        instruction_following = (
            "Let's think step by step and output the final answer within \\boxed{}."
        )

        question += " " + instruction_following
        return question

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

    # @property
    # def system_prompt(self):
    #     r"""Get system prompt for the dataset."""
    #     # R1 template
    #     system = """A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning processis enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\nUser: {question}\nAssistant: <think>"""
    #     return system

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
            prompt = self.format_prompt(item)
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

    def format_prompt(self, item: Dict[str, Any]) -> str:
        r"""Format the prompt for DAPO task."""
        question = item["question"].strip()
        instruction_following = (
            "Let's think step by step and output the final answer within \\boxed{}."
        )

        question += " " + instruction_following
        return question

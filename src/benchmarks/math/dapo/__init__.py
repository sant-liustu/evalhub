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

    @property
    def system_prompt(self):
        r"""Get system prompt for the dataset."""
        system = """Your role as an assistant involves thoroughly exploring questions through a systematic long thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution. In the Thought section, detail your reasoning process. Each step should include detailed considerations such as analyzing questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The solution should remain a logical, accurate, concise expression style and detail necessary step needed to reach the conclusion."""
        return system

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

import os
import pandas as pd
from os import PathLike
from pathlib import Path
from typing import Any, Dict, List, Tuple

import json
import orjson

from src.benchmarks.base import Dataset
from src.benchmarks.math.utils import extract_answer, grade_answer
from src.inference.utils import GenerationResult
from src.utils.pbar import get_progress_bar
from src.utils.logger import logger
from src.reward_score.prime_math import compute_score, verify_math_responses


SAMPLING_SAVE_PARAMS = ["temperature", "top_p", "max_tokens", "n_samples"]
TASK_SAVE_PARAMS = ["split", "begin", "end"]


class MathDataset(Dataset):
    r"""Dataset class for math reasoning problems."""

    def __init__(self, name: str = "math"):
        super().__init__(name)

    def load_tasks(self):
        r"""Load tasks from math reasoning dataset."""
        raise NotImplementedError

    def format_prompt(self, question: str) -> str:
        r"""Format the prompt for math reasoning task."""
        if self.template is not None:
            return self.template.format(question)
        else:
            return question

    def check_correct(self, extracted_answer: str, ground_truth: str) -> bool:
        r"""Check if the extracted answer is correct."""
        return grade_answer(extracted_answer, ground_truth)

    def get_save_path(self, output_dir: PathLike, file_name: str) -> Path:
        output_dir = Path(output_dir)
        
        # Customize the save path based on task and sampling parameters
        task_params = "-".join(
            [f"{param}_{self.task_config[param]}" for param in TASK_SAVE_PARAMS if param in self.task_config]
        )
        task_name = "-".join([self.name, task_params])
        model_name = self.config['model_name'].split('/')[-1]
        if model_name.find('checkpoint') >= 0:
            model_name = self.config['model_name'].split('/')[-2] + '_' + model_name
        sampling_params = "-".join(
            [f"{param}_{self.config[param]}" for param in SAMPLING_SAVE_PARAMS]
        )
        save_path = output_dir / task_name / model_name / f"{sampling_params}_{file_name}"
        os.makedirs(save_path.parent, exist_ok=True)
        return save_path

    def task_finish(self, output_dir: PathLike) -> bool:
        response_save_path = self.get_save_path(output_dir, "response.parquet")
        if response_save_path.exists():
            logger.info(f"Response file already exists: {response_save_path}")
            return True
        return False

    def save(self, results: List[GenerationResult], output_dir: PathLike) -> None:
        r"""Save raw and processed results to a file."""
        os.makedirs(output_dir, exist_ok=True)
        response_save_path = self.get_save_path(output_dir, "response.parquet")
        
        # Collect responses
        all_responses = []
        for sample in results:
            task_id = sample.task_id
            prompt = self.task_dict[task_id]['prompt']
            groundtruth = self.task_dict[task_id]['groundtruth']
            for res in sample.responses:
                response, finish_reason, prompt_tokens, completion_tokens = res
                all_responses.append([task_id, prompt, response, finish_reason, prompt_tokens, completion_tokens, groundtruth])
        response_df = pd.DataFrame(all_responses, columns=["task_id", "prompt", "response", "finish_reason", "prompt_tokens", "completion_tokens", "ground_truth"])
        response_df.to_parquet(response_save_path, index=False)
        logger.info(f"Saved responses to {response_save_path}")
        
        # Evaluate responses
        self.evaluate(response_save_path)

    def evaluate(self, response: PathLike) -> None:
        r"""Evaluate the responses."""
        output_dir = Path(response).parent
        file_name = Path(response).name
        if file_name.find("_response") >= 0:
            save_name = file_name.split("_response")[0]
        else:
            save_name = file_name.split('.parquet')[0]
        eval_save_path = os.path.join(output_dir, f"{save_name}_eval.parquet")
        summary_save_path = os.path.join(output_dir, f"{save_name}_summary.parquet")
        
        # Load responses
        response_df = pd.read_parquet(response)
        duplicate_cols = ['correct', 'extracted_answer']
        response_df = response_df.drop(columns=duplicate_cols, errors='ignore')
        logger.info(f"Loaded responses from {response}")
        
        # Evaluate responses
        verify_df = verify_math_responses(response_df, verbose=False)
        eval_df = pd.concat([response_df, verify_df], axis=1)
        eval_df.to_parquet(eval_save_path, index=False)
        logger.info(f"Saved evaluation results to {eval_save_path}")
        
        # Extract summary
        summary = self.extract_summary(eval_df)
        summary.to_parquet(summary_save_path, index=True)
        logger.info(f"Saved evaluation summary to {summary_save_path}")

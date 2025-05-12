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


SAMPLING_SAVE_PARAMS = ["temperature", "top_p", "max_tokens", "n_samples"]
TASK_SAVE_PARAMS = ["split", "begin", "end"]


class MathDataset(Dataset):
    r"""Dataset class for math reasoning problems."""

    def __init__(self, name: str = "math"):
        super().__init__(name)

    def load_tasks(self):
        r"""Load tasks from math reasoning dataset."""
        raise NotImplementedError

    def format_prompt(self, item: Dict[str, Any]) -> str:
        r"""Format the prompt for math reasoning task."""
        raise NotImplementedError

    def check_correct(self, extracted_answer: str, ground_truth: str) -> bool:
        r"""Check if the extracted answer is correct."""
        return grade_answer(extracted_answer, ground_truth)

    def save(self, results: List[GenerationResult], output_dir: PathLike) -> Path:
        r"""Save raw and processed results to a file."""
        os.makedirs(output_dir, exist_ok=True)
        output_dir = Path(output_dir)
        
        # Customize the save path based on task and sampling parameters
        task_params = "-".join(
            [f"{param}_{self.task_config[param]}" for param in TASK_SAVE_PARAMS if param in self.task_config]
        )
        task_name = "-".join([self.name, task_params])
        model_name = self.config['model_name'].split('/')[-1]
        sampling_params = "-".join(
            [f"{param}_{self.config[param]}" for param in SAMPLING_SAVE_PARAMS]
        )
        save_path = output_dir / task_name / model_name / f"{sampling_params}.parquet"
        summary_save_path = output_dir / task_name / model_name / f"{sampling_params}_summary.json"
        os.makedirs(save_path.parent, exist_ok=True)
        
        # Save the results in a parquet format
        save_data = []
        passk_scores_list = []
        score_summary = {}
        for sample in results:
            task_id = sample.task_id
            prompt = self.task_dict[task_id]['prompt']
            groundtruth = self.task_dict[task_id]['groundtruth']
            
            total_responses = len(sample.responses)
            total_correct = 0
            for response in sample.responses:
                extracted_answer = extract_answer(response)
                is_correct = self.check_correct(extracted_answer, groundtruth)
                total_correct += int(is_correct)
                save_data.append(
                    {
                        "task_id": task_id,
                        "prompt": prompt,
                        "ground_truth": groundtruth,
                        "response": response,
                        "extracted_answer": extracted_answer,
                        "correct": is_correct,
                    }
                )
            passk_scores = self.pass_at_k(
                n_samples=total_responses, n_correct=total_correct
            )
            passk_scores_list.append(passk_scores)
            sample_summary = {
                "task_id": task_id,
                "total_responses": total_responses,
                "total_correct": total_correct,
                "accuracy": total_correct / total_responses if total_responses > 0 else 0
            }
            sample_summary.update(passk_scores)
            score_summary[task_id] = sample_summary
        
        # Save responses    
        save_df = pd.DataFrame(save_data)
        save_df.to_parquet(save_path, index=False)

        # Save summary
        try:
            print("Calculating average pass_at_k scores...")
            avg_passk_scores = {}
            for k in passk_scores_list[0].keys():
                avg_passk_scores[k] = sum(
                    passk_scores[k] for passk_scores in passk_scores_list if k in passk_scores
                ) / len(passk_scores_list)
            score_summary["average_pass_at_k"] = avg_passk_scores
            print("Average pass_at_k scores:", avg_passk_scores)
            with open(summary_save_path, "w", encoding="utf-8") as f:
                json.dump(score_summary, f, indent=4)
        except Exception as e:
            print("Error calculating average pass_at_k scores:", e)
        
        return save_path

    def evaluate(self, solution: PathLike, output_dir: PathLike) -> Tuple[int, int, float]:
        r"""Evaluate the solution."""
        os.makedirs(output_dir, exist_ok=True)
        output_dir = Path(output_dir)
        predictions = []
        with open(solution, "rb") as f:
            for line in f:
                sample = orjson.loads(line)
                task_id = sample["task_id"]
                response = sample["response"]
                predictions.append((task_id, response))

        assert len(predictions) == len(self.groundtruth), (
            "Number of predictions and groundtruths must be the same"
        )
        correct, total, results = 0, len(predictions), []

        progress = get_progress_bar()

        with progress:
            eval_task = progress.add_task("[bold blue]Evaluating", total=total)

            for task_id, response in predictions:
                extracted_answer = extract_answer(response)
                ground_truth = self.groundtruth[task_id].answer
                is_correct = self.check_correct(extracted_answer, ground_truth)
                if is_correct:
                    correct += 1
                results.append(
                    {
                        "task_id": task_id,
                        "response": response,
                        "extracted_answer": extracted_answer,
                        "ground_truth": self.groundtruth[task_id].answer,
                        "correct": is_correct,
                    }
                )
                progress.update(
                    eval_task,
                    advance=1,
                    description=f"[bold blue]Evaluating ({correct / total:.1%} accuracy)",
                )

        accuracy = correct / total if total > 0 else 0
        result_path = output_dir / f"{self.name}_results.jsonl"
        with open(result_path, "wb") as f:
            for result in results:
                f.write(orjson.dumps(result) + b"\n")

        summary_path = output_dir / f"{self.name}_summary.json"
        summary = {"correct": correct, "total": total, "accuracy": accuracy}
        with open(summary_path, "wb") as f:
            f.write(orjson.dumps(summary))
        return correct, total, accuracy

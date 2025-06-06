from typing import Optional

from src.benchmarks import DATASET_MAP
from src.inference.generator import LLMGenerator
from src.utils.logger import logger
from src.utils.template import Template


def parse_sampling_params(sampling_params: dict) -> dict:
    r"""Parse sampling parameters from command line arguments."""
    ret = {}
    for param in sampling_params:
        key, value = param.split("=", 1)

        # Try to convert string values to appropriate types
        try:
            # Try as int
            if value.isdigit() or (value.startswith("-") and value[1:].isdigit()):
                value = int(value)
            # Try as float
            elif "." in value and all(
                part.isdigit() or (i == 0 and part.startswith("-") and part[1:].isdigit())
                for i, part in enumerate(value.split("."))
            ):
                value = float(value)
            # Try as bool
            elif value.lower() in ("true", "false"):
                value = value.lower() == "true"
        except ValueError:
            # Keep as string if conversion fails
            pass
        ret[key] = value
    return ret


def gen(
    model: str,
    ds_name: str,
    output_dir: str,
    sampling_params: dict,
    task_params: dict,
    template_name: Optional[str] = None,
) -> None:
    r"""Generate results for a given model and dataset."""
    assert ds_name in DATASET_MAP, f"Dataset {ds_name} not supported for generation"
    dataset = DATASET_MAP[ds_name](name=ds_name)
    dataset.config["model_name"] = model
    logger.info(f"Output directory: {output_dir}")
    
    # Set sampling parameters
    for key, value in sampling_params.items():
        try:
            dataset.config[key] = value
        except KeyError:
            logger.warning(f"Parameter {key} not supported!")
    
    # Set task parameters
    for key, value in task_params.items():
        try:
            dataset.task_config[key] = value
        except KeyError:
            logger.warning(f"Parameter {key} not supported!")
    logger.info(f"Successfully loaded {ds_name} task config: {dataset.task_config}, sampling_params: {dataset.config}")    
    
    # NOTE: This will override the system prompt in the dataset
    if template_name is not None:
        template = Template(template_name)
        dataset.template = template
        system_prompt = template.system
        if system_prompt == "":
            system_prompt = None
        logger.info(f"Using template {template_name}, system prompt:\n{system_prompt}")
    else:
        system_prompt = None
        logger.info("Using model default system prompt!")
    
    # Load tasks
    dataset.load_tasks()
    logger.info(f"Successfully loaded {ds_name} dataset, length: {len(dataset)}")

    # Check if task has been done
    if dataset.task_finish(output_dir):
        logger.info(f"Task {ds_name} has been done, skip generation.")
        return

    generator = LLMGenerator(dataset.config, system_prompt=system_prompt)
    results = generator.generate(dataset)
    dataset.save(results, output_dir)

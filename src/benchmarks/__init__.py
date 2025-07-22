from src.benchmarks.code.bigcodebench import BigCodeBenchDataset
from src.benchmarks.code.humaneval import HumanEvalDataset
from src.benchmarks.code.livecodebench import LiveCodeBenchDataset
from src.benchmarks.math.aime2024 import AIME2024Dataset
from src.benchmarks.math.aime2025 import AIME2025Dataset
from src.benchmarks.math.amc23 import AMC23Dataset
from src.benchmarks.math.minerva import MinervaDataset
from src.benchmarks.math.gsm8k import GSM8KDataset
from src.benchmarks.math.hendrycks_math import HendrycksMathDataset
from src.benchmarks.math.math500 import Math500Dataset
from src.benchmarks.math.olymmath import OlymMATHDataset
from src.benchmarks.math.math_rl import MathRLDataset
from src.benchmarks.math.dapo import DAPODataset
from src.benchmarks.math.math24o import Math24oDataset
from src.benchmarks.math.olympiadbench import OlympiadBenchDataset
from src.benchmarks.math.skywork_or1 import SkyworkOR1Dataset

DATASET_MAP = {
    "humaneval": HumanEvalDataset,
    "mbpp": HumanEvalDataset,
    "gsm8k": GSM8KDataset,
    "hendrycks_math": HendrycksMathDataset,
    "livecodebench": LiveCodeBenchDataset,
    "math500": Math500Dataset,
    "aime2024": AIME2024Dataset,
    "aime2025": AIME2025Dataset,
    "amc23": AMC23Dataset,
    "minerva": MinervaDataset,
    "olymmath": OlymMATHDataset,
    "olympiadbench": OlympiadBenchDataset,
    "math24o": Math24oDataset,
    "bigcodebench": BigCodeBenchDataset,
    "math_rl": MathRLDataset,
    "dapo": DAPODataset,
    "skyworkor1": SkyworkOR1Dataset,
}

EVALUATE_DATASETS = {
    "gsm8k", "hendrycks_math", "livecodebench", "math500", "aime2024", "aime2025", "amc23",
    "minerva", "olymmath", "olympiadbench", "math24o", "math_rl", "dapo", "skyworkor1"
}

THIRD_PARTY_DATASETS = {"humaneval", "mbpp", "bigcodebench"}

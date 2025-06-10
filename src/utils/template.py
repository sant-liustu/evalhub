PROMPT_TEMPLATES = {
    "qwen_math": {
        "system": "You are a helpful assistant.",
        "user_begin": "",
        "user_end": "Let's think step by step and output the final answer within \\boxed{}."
    },
    "qwen_math_cot": {
        "system": "Please reason step by step, and put your final answer within \\boxed{}.",
        "user_begin": "",
        "user_end": ""
    },
    "deepseek_math": {
        "system": "",
        "user_begin": "",
        "user_end": "Let's think step by step and output the final answer within \\boxed{}."
    },
    "r1_zero_math": {
        "system": "",
        "user_begin": "",
        "user_end": "Let's think step by step and output the final answer within \\boxed{}."
    },
    "dapo_math": {
        "system": "You are a helpful assistant.",
        "user_begin": "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n",
        "user_end": "\n\nRemember to put your answer on its own line after \"Answer:\"."
    }
}

class Template:
    r"""Class to manage prompt templates."""
    
    template_name: str
    system: str
    user_begin: str
    user_end: str

    def __init__(self, template_name: str):
        self.template = self.get_template(template_name)
        self.template_name = template_name
        self.system = self.template["system"]
        self.user_begin = self.template["user_begin"]
        self.user_end = self.template["user_end"]

    def get_template(self, template_name: str) -> dict:
        r"""Get the prompt template for a given model."""
        if template_name not in PROMPT_TEMPLATES:
            raise ValueError(f"Template {template_name} not found.")
        return PROMPT_TEMPLATES[template_name]

    def format(self, question: str) -> str:
        r"""Format the prompt for a given question."""
        return " ".join([
            self.user_begin,
            question,
            self.user_end
        ])
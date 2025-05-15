# curl -fsSL https://astral.sh/uv/install.sh | sh
# source $HOME/.local/bin/env
# uv venv --python 3.11
# source .venv/bin/activate

export PATH="$HOME/.local/bin:$PATH"
source ~/.bashrc

pip install -r requirements.txt
pip install -e ".[dev]"
# uv pip install "sglang[all]>=0.4.5"
# uv pip install sglang-router
pip install setuptools

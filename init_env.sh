curl -fsSL https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv venv --python 3.11
source .venv/bin/activate

uv pip install -r requirements.txt
uv pip install -e ".[dev]"
# uv pip install "sglang[all]>=0.4.5"
# uv pip install sglang-router
uv pip install setuptools

sudo apt install -y libsystemd-dev libudev-dev
git clone https://github.com/Syllo/nvtop.git
cd nvtop
git checkout 3.0.2
rm -rf build
mkdir build
cd build
cmake .. -DNVIDIA_SUPPORT=OFF -DAMDGPU_SUPPORT=ON -DINTEL_SUPPORT=OFF -DMSM_SUPPORT=OFF
sudo make install
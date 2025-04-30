MODEL=$1
GPUS=$2

export VLLM_ATTENTION_BACKEND=FLASH_ATTN_VLLM_V1
export VLLM_USE_V1=1
export VLLM_USE_TRITON_FLASH_ATTN=1

vllm serve ${MODEL} --distributed_executor_backend mp -dp ${GPUS} --port 30000


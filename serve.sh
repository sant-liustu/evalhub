export VLLM_ATTENTION_BACKEND=FLASH_ATTN_VLLM_V1
export VLLM_USE_V1=1
export VLLM_USE_TRITON_FLASH_ATTN=1

vllm serve /data/Blob_CentCA/base_models/Deepseek-R1-Distill/DeepSeek-R1-Distill-Qwen-32B --distributed_executor_backend mp -dp 8 --port 30000

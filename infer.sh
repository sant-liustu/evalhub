evalhub run --model /data/Blob_CentCA/base_models/Deepseek-R1-Distill/DeepSeek-R1-Distill-Qwen-32B \
    --output-dir /data/Blob_CentCA/xumeng/projects/rl_math_eval/DeepSeek-R1-Distill-Qwen-32B \
    --tasks math_rl \
    -p temperature=0.6 -p max_tokens=8192 -p n_samples=4 -p top_p=0.95 \
    -tp data_path=/data/Blob_CentCA/xumeng/data/llm_post/rl_math_dedup/Merged-v1 \
    -tp begin=0 -tp end=100000 \
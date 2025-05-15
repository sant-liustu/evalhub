MODEL=$1
GPUS=$2

# Kill old processes
current_pid=$$ 
pids=$(ps aux | grep 'serve_base_model.sh' | grep -v "$current_pid" | awk '{print $2}')
pids+=" $(ps aux | grep 'serve.sh' | grep -v "$current_pid" | awk '{print $2}')"
if [[ ! -z "$pids" ]]; then
    echo "Killing old processes: $pids"
    kill $pids 2>/dev/null
fi

echo "Serving model ${MODEL} on ${GPUS} GPUs..."

export VLLM_ATTENTION_BACKEND=FLASH_ATTN_VLLM_V1
export VLLM_USE_V1=1
export VLLM_USE_TRITON_FLASH_ATTN=1

for i in {1..10}; do
    ps aux | grep vllm | awk '{ print $2 }' | xargs -n1 kill -9
    ps aux | grep multiprocessing | awk '{ print $2 }' | xargs -n1 kill -9
    vllm serve ${MODEL} --distributed_executor_backend mp -dp ${GPUS} --port 30000
    if [ $? -eq 0 ]; then
        break
    fi
    echo "Attempt $i failed. Retrying..."
    sleep 5
done

# For base/instruct models, the default max_new_tokens is 2048. Please carefully check the model's default max_new_tokens in the generation_config file.
# To overwrite the max_new_tokens, use the following command:
# vllm serve ${MODEL} --distributed_executor_backend mp -dp ${GPUS} --port 30000 --max-model-len 32768 --generation-config vllm
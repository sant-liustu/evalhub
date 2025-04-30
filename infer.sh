CHUNK_SIZE=100
BEGIN_IDX=100000
END_IDX=100200
OUTPUT_DIR=OUTPUT_DIR
DATA_PATH=DATA_PATH

for ((begin=BEGIN_IDX; begin<END_IDX; begin+=CHUNK_SIZE)); do
    end=$((begin + CHUNK_SIZE))
    echo "Processing chunk from $begin to $end"
    evalhub run --model Qwen/QwQ-32B \
        --output-dir OUTPUT_DIR \
        --tasks math_rl \
        -p temperature=0.6 -p max_tokens=8192 -p n_samples=4 -p top_p=0.95 \
        -tp data_path=$DATA_PATH \
        -tp begin=$begin -tp end=$end
done

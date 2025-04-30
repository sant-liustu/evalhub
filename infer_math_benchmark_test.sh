MODEL=$1
OUTPUT_DIR=$2

evalhub run --model $MODEL \
    --output-dir $OUTPUT_DIR \
    --tasks aime2024 \
    -p temperature=0.6 -p max_tokens=8192 -p n_samples=4 -p top_p=0.95

evalhub run --model $MODEL \
    --output-dir $OUTPUT_DIR \
    --tasks aime2025 \
    -p temperature=0.6 -p max_tokens=8192 -p n_samples=4 -p top_p=0.95

evalhub run --model $MODEL \
    --output-dir $OUTPUT_DIR \
    --tasks amc23 \
    -p temperature=0.6 -p max_tokens=8192 -p n_samples=4 -p top_p=0.95

evalhub run --model $MODEL \
    --output-dir $OUTPUT_DIR \
    --tasks math500 \
    -p temperature=0.6 -p max_tokens=8192 -p n_samples=1 -p top_p=0.95

evalhub run --model $MODEL \
    --output-dir $OUTPUT_DIR \
    --tasks minerva \
    -p temperature=0.6 -p max_tokens=8192 -p n_samples=1 -p top_p=0.95


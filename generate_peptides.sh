#!/bin/bash
fh=193
nsamps=1000

gpus=(0 1 2 3 4 5 6 7)
seeds=({42..70..2} {110..138..2})
root_dir="outputs"

# config_names=("pt2" "quantum_sps" "distinguishable_sps" "gaussian" "bernoulli")
config_names=("pt2" "gaussian")


model_dirs=()
for config in "${config_names[@]}"; do
    for seed in "${seeds[@]}"; do
        dir_name="$root_dir/model/$config/seed_$seed"
        if [ -d "$dir_name" ]; then
            model_dirs+=("$dir_name")
        else
            echo "Warning: Directory does not exist: $dir_name"
        fi
    done
done

# Create a semaphore with the number of available GPUs
sem=$(mktemp -u /tmp/semaphore.XXXXXX)
mkfifo "$sem"
exec {fh}<>"$sem"
rm "$sem"

# Initialize the semaphore with the number of available GPUs
for ((i = 0; i < ${#gpus[@]}; i++)); do
    echo "${gpus[$i]}" >&${fh}
done

# Function to get the next available GPU
get_next_gpu() {
    read -u ${fh} gpu
    echo $gpu
}

for model_dir in "${model_dirs[@]}"; do
    # if [ -f "$model_dir/generated_peptides.txt" ]; then
    # 	echo "Generated peptides already exist for model directory: $model_dir at $model_dir/generated_peptides.txt, skipping..."
    # 	continue
    # fi
    gpu=$(get_next_gpu) # Get the next available GPU
    echo "Processing model directory: $model_dir on GPU: $gpu"
    {
        CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/gan_infer.py \
        --model_dir "$model_dir" \
        --hla_file data/unique_hla_allotypes.txt \
        --samples_per_condition $nsamps \
        --output_path "$model_dir/generated_peptides.txt"
        echo $gpu >&${fh} # Release the slot
    } &
    
done
wait
# Close the semaphore
exec {fh}>&-

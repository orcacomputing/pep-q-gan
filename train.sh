#!/bin/bash
fh=113
seeds=({42..70..2} {110..138..2})


# config_names=("pt2" "quantum_gbs" "distinguishable_gbs" "gaussian" "bernoulli")
config_names=("pt2" "gaussian")

gpus=(0 1 2 3 4 5 6 7)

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

# Debugging: Print the list of seeds and latent types
echo "Seeds: ${seeds[@]}"
echo "Config name: ${config_names[@]}"

for config_name in "${config_names[@]}"; do
    for seed in "${seeds[@]}"; do
        gpu=$(get_next_gpu) # Get the next available GPU
        idx=$(echo "${gpus[@]}" | tr ' ' '\n' | grep -n "^$gpu$" | cut -d: -f1)
        # Debugging: Print the selected GPU
        echo "Selected GPU: $gpu for seed: $seed config_name: $config_name"
        {
            CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/wgangp_train.py seed=$seed latent=$config_name
            echo $gpu >&${fh} # Release the slot
        } &
    done
done
wait
# Close the semaphore
exec {fh}>&-

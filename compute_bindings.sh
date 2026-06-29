#!/bin/bash
fh=311

root_dir="outputs"
netmhc_executable_path="netMHCpan-4.2/netMHCpan"

model_dirs=()

dir_name="$root_dir/model"
if [ -d "$dir_name" ]; then
    echo "Adding directory: $dir_name to processing list"
    model_dirs+=("$dir_name")
else
    echo "Warning: Directory does not exist: $dir_name"
fi


for model_dir in "${model_dirs[@]}"; do
    echo "Processing model directory: $model_dir"
    {
        .venv/bin/python scripts/netmhc_calc_binding.py \
        --results_dir "$model_dir" \
        --netmhc_executable_path $netmhc_executable_path
    } &
done
wait
# Close the semaphore
exec {fh}>&-

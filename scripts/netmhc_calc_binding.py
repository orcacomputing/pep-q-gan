import argparse
import os
import subprocess
from pathlib import Path

from joblib import Parallel, delayed


# make sure you have generated peptides for all models
# !generate_peptides.sh
def main():
    """Computes the binding affinities for generated peptides using netMHCpan."""
    parser = argparse.ArgumentParser(description="Analyze binding affinities for generated peptides")
    parser.add_argument("--netmhc_executable_path", type=str, required=True, help="Path to netMHCpan executable")
    parser.add_argument("--results_dir", type=str, default="outputs", help="Directory to store outputs")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    gen_peptides_dir = results_dir / "results" / "gen_peptides"
    netmhc_out_dir = results_dir / "results" / "netmhc_outputs"
    netmhc_executable_path = Path(args.netmhc_executable_path)

    # Find all generated peptides files in results_dir (recursively)
    seq_files = sorted([str(p) for p in Path(results_dir).rglob("generated_peptides.txt")])

    print(f"Found {len(seq_files)} generated peptides files to process with netMHCpan")

    # For each file in seq_files, create a folder in gen_peptides with latent and seed.
    # Then write a file per allele containing peptide-allele pairs.

    os.makedirs(gen_peptides_dir, exist_ok=True)

    def process_seq_file(file_name):
        # Extract latent type and seed from file_name
        parts = Path(file_name).parts
        latent_type = parts[-3]
        seed_part = parts[-2]
        seed = seed_part.split(":")[-1]

        # Create output directory: gen_peptides_<num_pep_per_allele>/<latent_type>/<seed>/
        out_dir = Path(gen_peptides_dir) / latent_type / seed
        if out_dir.exists():
            print(f"Output directory {out_dir} already exists, skipping file {file_name}")
            return
        out_dir.mkdir(parents=True, exist_ok=True)

        # Read peptide-allele pairs
        allele_to_peptides = {}
        with open(file_name) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 2:
                    continue
                peptide, allele = parts
                if len(peptide) < 8:
                    continue
                allele = allele.replace(":", "")
                allele_to_peptides.setdefault(allele, []).append(peptide)

        # Write a file per allele
        for allele, peptides in allele_to_peptides.items():
            allele_file = out_dir / f"{allele}.txt"
            with open(allele_file, "w") as af:
                for peptide in peptides:
                    af.write(f"{peptide}\n")

    Parallel(n_jobs=-1)(delayed(process_seq_file)(file_name) for file_name in seq_files)

    # # Use netMHC_bash to process each generated peptide file
    # netmhc_script = os.path.expanduser(netmhc_executable_path)
    # netmhc_script
    os.makedirs(netmhc_out_dir, exist_ok=True)

    # List all leaf directories in gen_peptides_dir using pathlib
    leaf_dirs = sorted(
        [
            p
            for p in Path(gen_peptides_dir).rglob("*")
            if p.is_dir() and not any(child.is_dir() for child in p.iterdir())
        ]
    )
    print(f"Found {len(leaf_dirs)} directories to process with netMHCpan")

    def run_netmhc_for_dir(dir_name):
        # Extract latent type and seed from dir_name
        parts = Path(dir_name).parts
        latent_type = parts[-2]
        seed = parts[-1]

        # Output directory for this run
        out_dir = Path(netmhc_out_dir) / latent_type / seed
        if out_dir.exists():
            print(f"Output directory {out_dir} already exists, skipping file {dir_name}")
            return
        if netmhc_executable_path.exists():
            out_dir.mkdir(parents=True, exist_ok=True)

            # Run netMHC_bash for each allele file in gen_peptides/<latent_type>/<seed>/
            allele_dir = Path(gen_peptides_dir) / latent_type / seed
            for allele_file in allele_dir.glob("*.txt"):
                allele = allele_file.stem
                output_file_csv = out_dir / f"{allele}_netmhc.csv"
                output_file = out_dir / f"{allele}_netmhc.txt"
                cmd_args = [
                    str(netmhc_executable_path),
                    "-p",
                    "-f",
                    str(allele_file),
                    "-a",
                    allele,
                    "-xls",
                    "-xlsfile",
                    str(output_file_csv),
                ]
                with open(output_file, "w") as f_out:
                    subprocess.run(cmd_args, stdout=f_out, stderr=subprocess.DEVNULL)

    Parallel(n_jobs=-1)(delayed(run_netmhc_for_dir)(dir_name) for dir_name in leaf_dirs)


if __name__ == "__main__":
    main()

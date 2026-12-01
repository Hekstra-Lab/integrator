"""Scale, merge, refine and peak-pick ONE reflection file.

`dials.scale` then `dials.merge` at their defaults, then `phenix.refine`
through the dataset's own .eff with the merged MTZ substituted in, then
`rs.find_peaks`. The phase label handed to the peak search is read back out
of that .eff rather than hardcoded, because phenix 2.0 writes PANOM where
1.20 wrote PHANOM.

Called once per file by `cannon/03_pipeline.sh`; the config comes from
`post_config.py`.

`--merged` takes the i-th of the config's `merged_mtz` instead, for a model
that merges internally: no DIALS step, the same .eff, and the phenix output in
`phenix_<columns>/` beside the MTZ so that the intensity and amplitude
refinements of one file do not overwrite each other.
"""

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path

from integrator.utils import load_config, phenix


@dataclass
class Config:
    """Schema for `dials_phenix_cfg.yaml`"""

    refl_files: list  # list of refl files to process
    expt_file: str  # dials.expt file for data used to make dataset
    phenix_env: str  # path to phenix
    phenix_eff: str  # phenix.eff file used on reference data
    pdb: str  # reference pdb file
    columns: str = "intensity"
    merged_mtz: list | None = None
    user_selected_labels: str = ""
    french_wilson_scale: bool = True


def parse_args():
    parser = argparse.ArgumentParser(description="Run Phenix on a scaled.refl")

    parser.add_argument(
        "--config",
        type=str,
        help="Path to dials_phenix_cfg.yaml",
    )
    parser.add_argument(
        "--index",
        type=int,
        help="For multi file processing; denotes the ith .refl file to process",
    )
    parser.add_argument(
        "--merged",
        action="store_true",
        help="Refine the ith merged_mtz directly, with no DIALS step",
    )

    return parser.parse_args()


def run_phenix(
    phenix_env,
    mtz_file,
    phenix_eff,
    phenix_dir=None,
):
    # Create the phenix directory first
    if phenix_dir is None:
        phenix_dir = Path(mtz_file).parent / "phenix_out"
    phenix_dir = Path(phenix_dir)
    phenix_dir.mkdir(parents=True, exist_ok=True)

    # Construct the phenix.refine command with proper escaping
    refine_command = f"phenix.refine {Path(phenix_eff).resolve()} overwrite=true"

    # refined_mtz_out = phenix_dir + "/refine_001.mtz"
    refined_mtz_out = mtz_file

    # the phase label this eff asks for: the version default moved from PHANOM
    # (1.20) to PANOM (2.0), and naming the absent one raises a KeyError
    peaks_command = (
        "rs.find_peaks *[0-9].mtz *[0-9].pdb "
        f"-f ANOM -p {phenix.requested_phase_label(phenix_eff)} "
        "-z 5.0 -o peaks.csv"
    )

    # `phenix_env` may be an install prefix or a phenix_env.sh; phenix 2.0 has
    # to be the former (see integrator/utils/phenix.py)
    prelude = phenix.shell_prelude(env_script=phenix_env, install=phenix_env)
    full_command = f"{prelude} && cd {phenix_dir} && {refine_command} && {peaks_command}"

    try:
        # Use subprocess.run instead of Popen for better error handling
        result = subprocess.run(
            full_command,
            shell=True,
            executable="/bin/bash",
            capture_output=True,  # Capture both stdout and stderr
            text=True,  # Convert output to string
            check=True,  # Raise CalledProcessError on non-zero exit
        )
        print("Phenix command completed successfully")
        return result
    except subprocess.CalledProcessError as e:
        print(f"Command failed with error code: {e.returncode}")
        print(
            "Command that failed:", full_command
        )  # Print the actual command for debugging
        print("Working directory:", phenix_dir)
        print("Standard Output:")
        print(e.stdout)
        print("Error Output:")
        print(e.stderr)
        raise


# Define the update_phenix_eff function to update Phenix configuration
def update_phenix_eff(
    phenix_eff_template,
    updated_phenix_eff,
    mtz_file,
):
    with open(phenix_eff_template) as file:
        lines = file.readlines()

    with open(updated_phenix_eff, "w") as file:
        for line in lines:
            if 'file = "$MTZFILE"' in line:
                line = f'      file = "{mtz_file}"\n'
            file.write(line)


def run_shell(cmd: str, *, cwd: Path | None = None):
    r = subprocess.run(
        cmd,
        shell=True,
        executable="/bin/bash",
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        print("FAILED CMD:", cmd)
        print("CWD:", cwd)
        print("STDOUT:\n", r.stdout)
        print("STDERR:\n", r.stderr)
        raise RuntimeError(f"Command failed (exit {r.returncode})")
    return r


# Function to process a single reflection file
def process_single_refl(
    refl_file,
    expt_file,
    phenix_env,
    phenix_eff,
    paired_ref_eff: str | None = None,
    paired_model_eff: str | None = None,
):
    print(f"Processing reflection file: {refl_file}")

    # dirs and filenames
    parent_dir = Path(refl_file).parent
    output_dir = parent_dir / "dials"

    print("output directory:", output_dir)

    scaled_refl_out = output_dir / "dials_scaled.refl"
    scaled_expt_out = output_dir / "dials_scaled.expt"

    # Make output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run dials.scale
    scale_command = (
        f"dials.scale '{refl_file}' '{expt_file}' "
        f"output.reflections='{scaled_refl_out}' "
        f"output.experiments='{scaled_expt_out}' "
        f"output.html='{output_dir}/scaling.html' "
        f"output.log='{output_dir}/scaling.log' "
    )
    print("Executing scale command:", scale_command)
    run_shell(scale_command)

    # Run dials.merge
    merge_mtz_out = output_dir / "merged.mtz"
    merge_command = (
        f"dials.merge '{scaled_refl_out}' '{scaled_expt_out}' "
        f"output.log='{output_dir}/merged.log' "
        f"output.html='{output_dir}/merged.html' "
        f"output.mtz='{merge_mtz_out}'"
    )
    print("Executing merge command:", merge_command)
    run_shell(merge_command)

    # Update phenix.eff and run phenix
    updated_phenix_eff = output_dir / "phenix_updated.eff"
    print("updated phenix.eff: ", updated_phenix_eff)
    update_phenix_eff(phenix_eff, updated_phenix_eff, merge_mtz_out)

    run_phenix(
        phenix_env,
        merge_mtz_out,
        updated_phenix_eff,
    )

    print(f"Completed processing for {refl_file}")


def process_merged_mtz(mtz_file, phenix_env, phenix_eff, columns):
    """phenix.refine and rs.find_peaks on a merged MTZ the model wrote."""
    print(f"Processing merged MTZ: {mtz_file} ({columns})")
    phenix_dir = Path(mtz_file).parent / f"phenix_{columns}"
    phenix_dir.mkdir(parents=True, exist_ok=True)
    updated_phenix_eff = phenix_dir / "phenix_updated.eff"
    update_phenix_eff(phenix_eff, updated_phenix_eff, mtz_file)
    run_phenix(phenix_env, mtz_file, updated_phenix_eff, phenix_dir=phenix_dir)
    print(f"Completed processing for {mtz_file}")


def main():
    args = parse_args()

    cfg_path = args.config
    file_index = args.index

    config = load_config(cfg_path)
    paths = Config(**config)

    if args.merged:
        mtzs = paths.merged_mtz or []
        if file_index >= len(mtzs):
            raise ValueError(f"file_index out of range: file_index={file_index}")
        process_merged_mtz(
            mtz_file=mtzs[file_index],
            phenix_env=paths.phenix_env,
            phenix_eff=paths.phenix_eff,
            columns=paths.columns,
        )
        return

    if file_index >= len(paths.refl_files):
        raise ValueError(f"file_index out of range: file_index={file_index}")

    refl_file = paths.refl_files[file_index]
    process_single_refl(
        refl_file=refl_file,
        expt_file=paths.expt_file,
        phenix_env=paths.phenix_env,
        phenix_eff=paths.phenix_eff,
    )


# Main execution for single file processing
if __name__ == "__main__":
    main()

# Shared paths for the full-data p13defect8 re-extraction (sourced by all steps).
REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
HERE=$REPO/workflows/mfx101555026/scripts/reextract_p13defect8
EXTRACT=$REPO/workflows/mfx101555026/scripts/extraction
DATA_DIR=$BASE/all_runs_269_289_no275_024_rg101_integrated
NEW_MASK=$BASE/masks/r0269_pam_stddev_border2_combined_plus_p13defect8.mask

# NEW outputs (must not exist before the run)
TASK_BASE=$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_p13defect8_reextract_tasks
NEW_DATA=$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_p13defect8_reextract
NEW_CHUNKS=$NEW_DATA/chunks_sqrt_squareplus
WORK=$BASE/defectmask_p13_work/reextract

# EXISTING datasets, read only (comparison references)
JULY_TASKS=$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_chunks
JULY_DATA=$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101
CORR_DATA=$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid
FIXA_DATA=$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid_p13defect8

ENV_V2=/sdf/data/lcls/ds/prj/prjlumine22/results/thaoh/micromamba/envs/integrator-cuda-dev-v2
EXPECTED_N_IMAGES=124975

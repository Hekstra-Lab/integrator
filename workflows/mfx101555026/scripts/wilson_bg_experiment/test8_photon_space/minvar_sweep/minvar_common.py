"""Shared constants for the Test 8 Claude obs_min_var sweep (stdlib only)."""

import os

REPO = "/sdf/home/t/thaoh/s3df_practice/integrator"
CONFIG_DIR = os.path.join(REPO, "workflows/mfx101555026/configs")
REF_CONFIG = os.path.join(
    CONFIG_DIR, "mfx_chunked_sqrt_squareplus_collision_n10_test8_claude.yaml"
)
BASE = "/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx"
RUNS_DIR = os.path.join(BASE, "small_data_diagnostic/runs_n10")
CHUNK_DIR = os.path.join(BASE, "small_data_diagnostic/collision_shoeboxes_n10/chunks")
SWEEP_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SWEEP_DIR, "results")

# (tag, yaml value string, float value, run name)
SWEEP = [
    ("minvar001", "0.01", 0.01, "collision_train_predict_n10_test8_claude_minvar001"),
    ("minvar01", "0.1", 0.1, "collision_train_predict_n10_test8_claude_minvar01"),
    ("minvar05", "0.5", 0.5, "collision_train_predict_n10_test8_claude_minvar05"),
    ("minvar1", "1.0", 1.0, "collision_train_predict_n10_test8_claude_minvar1"),
]

# the original (Oct 20) Test 8 Claude run, obs_min_var=1.0, A100 job 41414607
ORIGINAL_CLAUDE_RUN = "collision_train_predict_n10_test8_claude"


def config_path(tag):
    return os.path.join(
        CONFIG_DIR,
        "mfx_chunked_sqrt_squareplus_collision_n10_test8_claude_%s.yaml" % tag,
    )

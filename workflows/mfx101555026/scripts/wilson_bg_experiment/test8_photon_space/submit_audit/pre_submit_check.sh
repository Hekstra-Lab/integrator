B=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
R=$B/small_data_diagnostic/runs_n10
A=/sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/scripts/wilson_bg_experiment/test8_photon_space/submit_audit
for v in baseline kevin kevin_control claude; do d=$R/collision_train_predict_n10_test8_$v; [[ -e $d ]] && echo "EXISTS $d" || echo "absent  $v"; done
du -sh $R/collision_train_predict_n10/files/checkpoints/epoch=0024.ckpt
df -h $B | tail -1
ls $R
(cd $B/small_data_diagnostic/collision_shoeboxes_n10/chunks && find . -type f | sort | xargs sha256sum) > $A/n10_chunks_sha256_before.txt
(cd $R && for d in */; do case $d in *test8*) ;; *) find "$d" -type f -printf "%p %s %T@\n";; esac; done | sort) > $A/tests1to7_runs_manifest_before.txt
wc -l $A/n10_chunks_sha256_before.txt $A/tests1to7_runs_manifest_before.txt

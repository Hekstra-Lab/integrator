B=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
R=$B/small_data_diagnostic/runs_n10
L=$B/logs
for pair in "claude 41414607" "kevin 41438944"; do
  set -- $pair; v=$1; j=$2; D=$R/collision_train_predict_n10_test8_$v
  O=$(ls $L/*test8_${v}_${j}.out 2>/dev/null); E=$(ls $L/*test8_${v}_${j}.err 2>/dev/null)
  echo "################ $v  job $j"
  echo "log out: $O"; echo "log err: $E"; echo "run dir: $D"
  grep -E "^Host:|GPU|cuda:|Training finished|global_step=|max\|dB|CONFIRMED|COMPLETE|ERROR|rows=|ELBO history" "$O"
  echo "-- step summary:"; cat $D/test8_step_summary.json 2>&1 | tr -d '\n' | cut -c1-600; echo
  echo "-- checkpoints: $(ls $D/files/checkpoints/epoch=*.ckpt 2>/dev/null | wc -l) files; predict dirs: $(ls -d $D/predictions/epoch_* 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
  echo "-- loss history: $(wc -l < $D/test8_loss_history.csv 2>/dev/null) lines"
  echo "-- err grep (errors/tracebacks/nan/oom):"
  tr '\r' '\n' < "$E" | grep -iE "traceback|error|nan|inf\b|out of memory|oom|killed|preempt|cancel" | grep -v "UserWarning" | sort | uniq -c | head -10
  echo "-- unique warnings:"
  tr '\r' '\n' < "$E" | grep -iE "warn" | sed -E 's/[0-9]+/N/g' | sort | uniq -c | sort -rn | head -10
done
echo "################ integrity"
(cd $B/small_data_diagnostic/collision_shoeboxes_n10/chunks && find . -type f | sort | xargs sha256sum) | diff -q - /sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/scripts/wilson_bg_experiment/test8_photon_space/submit_audit/n10_chunks_sha256_before.txt && echo "n10 chunks UNCHANGED"
(cd $R && for d in */; do case $d in *test8*) ;; *) find "$d" -type f -printf "%p %s %T@\n";; esac; done | sort) | diff -q - /sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/scripts/wilson_bg_experiment/test8_photon_space/submit_audit/tests1to7_runs_manifest_before.txt && echo "Tests 1-7 outputs UNCHANGED"

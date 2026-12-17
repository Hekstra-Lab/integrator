import numpy as np, polars as pl
R="/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/small_data_diagnostic/runs_n10"
C="/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/small_data_diagnostic/collision_shoeboxes_n10/chunks"
HC=6.62607015*2.99792458/1.602176634
w=np.load(f"{C}/wilson_bg_running_sums.npy",allow_pickle=True).item()
t={v:pl.read_parquet(f"{R}/collision_train_predict_n10_test8_{v}/predictions/test_preds_all.parquet").filter(pl.col("epoch")==2524).sort("refl_ids") for v in ("claude","kevin")}
c,k=t["claude"],t["kevin"]
g=HC/c["wavelength"].to_numpy(); I=c["intensity.sum.value"].to_numpy()
pm=w["G_array"][c["image_id"].to_numpy().astype(int)]*np.exp(-2*w["B_array"][c["image_id"].to_numpy().astype(int)]/(4*c["d"].to_numpy()**2))
qc=c["qi_mean"].to_numpy(); qk=k["qi_mean"].to_numpy()/g
print(f"{'CCTBX I bin':>14} {'n':>4} {'med I':>8} {'med prior':>9} {'claude qi':>9} {'kevin qi/g':>10} {'kevin/claude':>12}")
for lo,hi in ((-1e9,10),(10,50),(50,200),(200,500),(500,1e9)):
    m=(I>=lo)&(I<hi)
    print(f"{lo:>6.0f}..{hi:<7.0f} {m.sum():>4} {np.median(I[m]):>8.1f} {np.median(pm[m]):>9.2f} {np.median(qc[m]):>9.2f} {np.median(qk[m]):>10.2f} {np.median(qk[m]/qc[m]):>12.3f}")
print(f"1/gain median = {np.median(1/g):.3f}")

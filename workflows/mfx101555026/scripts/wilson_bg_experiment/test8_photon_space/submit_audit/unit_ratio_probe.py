import numpy as np, polars as pl, torch
R="/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/small_data_diagnostic/runs_n10"
HC=6.62607015*2.99792458/1.602176634
d={}
for v in ("claude","kevin"):
    t=pl.read_parquet(f"{R}/collision_train_predict_n10_test8_{v}/predictions/test_preds_all.parquet").filter(pl.col("epoch")==2524).sort("refl_ids")
    d[v]=t
    g=HC/t["wavelength"].to_numpy(); I=t["intensity.sum.value"].to_numpy(); bg=t["background.mean"].to_numpy()
    qi=t["qi_mean"].to_numpy(); qb=t["qbg_mean"].to_numpy(); b=I>500; ok=bg>0.5
    print(f"{v:7s} raw qi/I (I>500) {np.median(qi[b]/I[b]):7.3f} | raw qbg/bg.mean {np.median(qb[ok]/bg[ok]):7.3f} | gain med {np.median(g):.4f}")
g=HC/d["claude"]["wavelength"].to_numpy()
for c in ("qi_mean","qbg_mean"):
    r=d["kevin"][c].to_numpy()/(g*d["claude"][c].to_numpy())
    print(f"kevin/(gain*claude) {c}: median {np.median(r):.3f}  IQR [{np.percentile(r,25):.3f},{np.percentile(r,75):.3f}]")
# last-layer head biases/weights: where the scale lives
for v in ("claude","kevin"):
    sd=torch.load(f"{R}/collision_train_predict_n10_test8_{v}/files/checkpoints/epoch=2524.ckpt",map_location="cpu",weights_only=False)["state_dict"]
    for k in sd:
        if any(s in k for s in ("qi.linear_loc","qi.linear_scale","qbg.linear_mu","qbg.linear_fano")):
            w=sd[k]; print(f"  {v:7s} {k:45s} " + (f"bias={w.item():+.4f}" if w.numel()==1 else f"|w|={w.norm():.4f} sum(w)={w.sum():+.4f}"))

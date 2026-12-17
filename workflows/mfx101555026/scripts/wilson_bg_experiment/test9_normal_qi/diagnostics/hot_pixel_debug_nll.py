import sys; sys.path.insert(0,'/sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/scripts/wilson_bg_experiment/test9_normal_qi/diagnostics')
import numpy as np, polars as pl, torch
import hot_pixel_audit as hpa
O=hpa.BASE/'smoke/test9_nan_diag/hot_pixel_audit'
cd, dl, models, info = hpa.build_models(torch.device('cpu'))
dirs=hpa.chunk_dirs()
p=pl.read_csv(O/'cf_per_reflection.csv').filter(pl.col('set')=='hot_t9_neg').head(2)
b=hpa.load_rows(dirs, list(dl.numeric_columns), p['chunk_idx'].to_numpy(), p['row'].to_numpy())
c,s,m,md=b
am=torch.where(m,c,torch.full_like(c,-1e30)).argmax(1)
m2=m.clone(); m2[torch.arange(2),am]=False
for name,mk in (('orig',m),('masked',m2)):
  for kind,mdl in models.items():
    torch.manual_seed(0)
    with torch.no_grad():
      out=mdl(c,s,mk,md); fo=out['forward_out']; L=mdl.loss
      gain=L.get_gain(md,2,fo['rates']); cph=fo['counts']/gain[:,None]
      ll=L.observation_model(fo['rates'],cph)  # (B,S,P)
      contrib=-(ll.mean(1)*fo['mask'].squeeze(-1))
      print(name,kind,'mask shape',tuple(fo['mask'].shape),'mask sum',fo['mask'].squeeze(-1).sum(1).tolist(),'nll',contrib.sum(1).tolist())
      i=0; top=torch.topk(contrib[i],5)
      for v,j in zip(top.values,top.indices):
        print('   pix',int(j),'contrib %.4g'%v,'y %.4g'%cph[i,j],'rate mean %.4g'%fo['rates'][i,:,j].mean(),'mask',bool(fo['mask'].squeeze(-1)[i,j]))
      print('   y quantiles',np.quantile(cph[i].numpy(),[0,.01,.5,.99,1]).round(2))

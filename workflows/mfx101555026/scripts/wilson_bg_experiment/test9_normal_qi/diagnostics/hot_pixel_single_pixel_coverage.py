# READ-ONLY: every shoebox (row) whose 25x25 window covers detector pixel (13, x=160, y=135);
# value of that pixel in each, mask flag, and whether hot. Writes only to $O.
import numpy as np, glob, json, polars as pl
from multiprocessing import Pool
P, X, Y = 13, 160, 135
def one(c):
    with np.load(c + '/metadata.npz') as m:
        pn, x0, y0, img, wl = m['panel'], m['bbox.0'], m['bbox.2'], m['image_id'], m['wavelength']
    sel = np.flatnonzero((pn == P) & (x0 <= X) & (X < x0 + 25) & (y0 <= Y) & (Y < y0 + 25))
    if not sel.size: return None
    pix = ((Y - y0[sel]) * 25 + (X - x0[sel])).astype(int)
    cnt = np.load(c + '/counts.npy', mmap_mode='r'); mk = np.load(c + '/mask.npy', mmap_mode='r')
    v = np.array([cnt[r, p] for r, p in zip(sel, pix)], np.float32); mv = np.array([mk[r, p] for r, p in zip(sel, pix)])
    return pl.DataFrame({'chunk': c.split('/')[-1], 'row': sel, 'image_id': img[sel], 'raw': v, 'ph': v / (12.398419843320026 / wl[sel]), 'mask_true': mv})
chunks = sorted(glob.glob('/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid/chunks_sqrt_squareplus/chunk_*'))
with Pool(30) as p: parts = [x for x in p.map(one, chunks, chunksize=8) if x is not None]
df = pl.concat(parts); df.write_parquet('/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/smoke/test9_nan_diag/hot_pixel_audit/pixel_13_160_135_all_covering_rows.parquet')
per_img = df.group_by('image_id').agg(pl.col('raw').max())
r = {'n_rows_covering': df.height, 'n_images_covering': per_img.height,
     'n_images_total': 124975,
     'frac_images_where_pixel_hot(>5000ph)': float((per_img['raw'] > 5000 * 9.6).mean()),
     'raw_value_counts_top': df['raw'].round(2).value_counts(sort=True).head(8).to_dicts(),
     'frac_rows_mask_true': float(df['mask_true'].mean()),
     'raw_quantiles': {str(q): float(df['raw'].quantile(q)) for q in (0, 0.01, 0.05, 0.5, 0.95, 1)}}
json.dump(r, open('/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/smoke/test9_nan_diag/hot_pixel_audit/pixel_13_160_135_summary.json', 'w'), indent=1, default=str); print(json.dumps(r, indent=1, default=str))

import numpy as np
def smooth(x,w):
    if w==3:return x
    # Quadratic Savitzky-Golay filter with polynomial boundary fits.
    v=np.vander(np.arange(w),3)
    h=v@np.linalg.pinv(v)
    y=np.empty_like(x)
    y[:2]=h[:2]@x[:5]
    y[-2:]=h[-2:]@x[-5:]
    y[2:-2]=np.lib.stride_tricks.sliding_window_view(x,5,axis=0)@h[2]
    return y
from pathlib import Path
def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
    return list(zip(edges[::2], edges[1::2]))


def enhance(raw, visibility, fps, threshold, gap_seconds, window_seconds):
    marked = raw.copy()
    observed = np.isfinite(raw).all(axis=2) & (visibility >= threshold)
    marked[~observed] = np.nan
    filled = np.zeros(observed.shape, dtype=bool)
    max_gap = int(round(gap_seconds * fps))
    for joint in range(33):
        valid = observed[:,joint].copy()
        for a,b in runs(~valid):
            if a > 0 and b < len(raw) and b-a <= max_gap and valid[a-1] and valid[b]:
                alpha = np.arange(1,b-a+1)[:,None] / (b-a+1)
                marked[a:b,joint] = marked[a-1,joint]*(1-alpha) + marked[b,joint]*alpha
                filled[a:b,joint] = True
    window = max(3, int(round(window_seconds * fps)) | 1)
    smoothed = marked.copy()
    for joint in range(33):
        for a,b in runs(np.isfinite(marked[:,joint]).all(axis=1)):
            w = min(window, (b-a) if (b-a)%2 else (b-a-1))
            if w >= 3:
                smoothed[a:b,joint] = smooth(marked[a:b,joint],w)
    return np.where(np.isfinite(smoothed),smoothed,raw)


if __name__=='__main__':
    Path('cache').mkdir(exist_ok=True)
    for f in sorted(Path('data').glob('*.npz')):
        a=np.load(f)['raw']
        x=a[:,:,:3]
        clean=enhance(x,a[:,:,3],30,.5,.5,.15)
        np.savez('cache/'+f.name,base=x,clean=clean,arm=clean[:,[11,12,13,14,15,16,23,24,25,26,27,28]]-clean[:,23:25].mean(1,keepdims=True))

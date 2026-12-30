from pathlib import Path
import numpy as np
import csv
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import StandardScaler

base=Path(__file__).resolve().parent/'lab1'
out=base/'motion'
clips=np.load(base/'clips.npz')
emo=clips['labels']
actor=np.array([int(Path(f).stem.split('-')[-1]) for f in clips['clips']])
from sklearn.metrics.pairwise import euclidean_distances
keys=['nose','geometry','statistics','brightness','combined','middle_5','stats_5','steps']
def raw_data():
    cache=base.parents[1]/'video_feature_classification/lab2/cache/Ryerson_train'
    meta=np.load(cache.with_suffix('.npz'))
    lengths=meta['lengths']
    mid=np.memmap(cache.with_suffix('.bin'),mode='r',dtype='float32').reshape(-1,1717)[np.cumsum(lengths)-lengths+lengths//2].astype(float)
    np.testing.assert_allclose(mid[:,:17],np.load(base/'geometry.npz')['features'],atol=1e-6)
    return [np.load(base/(key+'.npz'))['features'] for key in keys[:3]]+[mid[:,17:],mid]+[np.load(out/(key+'.npz'))['features'] for key in keys[5:]]

def compare():
    with (out/'other_actors.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['features','emotion_pct_other_actors'])
        for key,raw in zip(keys,raw_data()):
            x=StandardScaler().fit_transform(raw)
            dist=euclidean_distances(x,squared=True)
            dist[actor[:,None]==actor[None,:]]=np.inf
            idx=np.argpartition(dist,9,axis=1)[:,:10]
            assert np.all(actor[idx]!=actor[:,None])
            val=np.mean(emo[idx]==emo[:,None])*100
            writer.writerow([key,val])
            print(key,val)

if __name__=='__main__':
    with threadpool_limits(limits=2):
        compare()



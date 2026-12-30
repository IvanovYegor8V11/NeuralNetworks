from pathlib import Path
import sys,csv
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data_visualization import dataviz as lab

base=lab.OUTPUT
out=base/'motion'
out.mkdir(exist_ok=True)
clips=np.load(base/'clips.npz')
emo=clips['labels']
actor=np.array([int(Path(f).stem.split('-')[-1]) for f in clips['clips']])

def stats(x):
    return np.concatenate([f(x,axis=0) for f in (np.mean,np.std,np.min,np.max)])

def score(x):
    idx=lab.NearestNeighbors(n_neighbors=10).fit(x).kneighbors(return_distance=False)
    assert not (idx==np.arange(len(x))[:,None]).any()
    return [100*np.mean(v[idx]==v[:,None]) for v in (emo,actor)]

def extract():
    data=lab.AVDBParser(*lab.dataset_paths('Ryerson','train')).get_data()
    g=[]
    for i,c in enumerate(data):
        frames=sorted(c.data_samples,key=lambda s:int(Path(s.img_rel_path).stem))
        assert Path(frames[0].img_rel_path).parent.name==clips['clips'][i] and c.labels==emo[i]
        g.append(lab.frame_geometry(np.asarray([s.landmarks for s in frames])))
    print('clips/min/max',len(g),min(map(len,g)),max(map(len,g)))
    np.testing.assert_allclose(np.stack([stats(x) for x in g]),np.load(base/'statistics.npz')['features'])
    result={}
    for n in (5,1,3,7):
        delta=[x-x[:n].mean(axis=0) for x in g]
        result['middle_'+str(n)]=np.stack([x[len(x)//2] for x in delta])
        result['stats_'+str(n)]=np.stack([stats(x) for x in delta])
    result['steps']=np.stack([stats(np.diff(x,axis=0)) for x in g])
    return result

def run():
    lab.torch.set_num_threads(4)
    data=extract()
    with (out/'sensitivity.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['features','emotion_pct','actor_pct'])
        for key,raw in data.items():
            vals=score(lab.StandardScaler().fit_transform(raw))
            writer.writerow([key,*vals])
            print(key,vals)
    with (out/'new.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['features','space','emotion_pct','actor_pct'])
        for key in ['middle_5','stats_5','steps']:
            raw=data[key]
            x=lab.StandardScaler().fit_transform(raw)
            pca=lab.PCA(n_components=2,svd_solver='full').fit_transform(x)
            np.savez(out/(key+'.npz'),features=raw,pca=pca)
            for name,pts in [('original',x),('PCA',pca)]:
                writer.writerow([key,name,*score(pts)])
            p=lab.squareform(lab._joint_probabilities(lab.euclidean_distances(x,squared=True),30,False))
            for seed in lab.SEEDS:
                pts,kl=lab.Wrapper(lab.TSNE(len(emo),seed=seed),epochs=500).fit(p)
                assert np.isfinite(pts).all() and len(kl)==501
                np.savez(out/f'{key}_{seed}.npz',points=pts,kl=kl)
                vals=score(pts)
                print(key,seed,vals,flush=True)
                writer.writerow([key,seed,*vals])
                f.flush()

if __name__=='__main__':
    with threadpool_limits(limits=4):
        run()

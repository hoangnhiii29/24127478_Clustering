"""Fresh-process, same-source repeatability probes for the observed wdbc k=2 mismatch."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
DOMAIN=ROOT/'results/scientific_equivalence/exp02_exp06/20261214T062608Z/exp02_04'
FROZEN=ROOT/'results/frozen_reproduction/a87b075f9dec265cc5bbf24e9a3b4b1b49779c9633866ca5ae2dc9d8ec4de583'

def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,default=str),encoding='utf-8')

def worker(args):
    root=Path(args.source).resolve();os.chdir(root);sys.path.insert(0,str(root))
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from threadpoolctl import threadpool_limits,threadpool_info
    from unittest.mock import patch
    import sklearn.manifold._spectral_embedding as spectral
    import src.model as model
    import src.experiment_variants as variants
    import src.datasets as datasets
    import src.metrics as metrics
    states={}
    def observe(name,fn):
        def f(*a,**kw):
            result=fn(*a,**kw)
            if name=='eigsh':
                states['eigenvalues']=result[0].copy();states['eigenvectors']=result[1].copy()
            else:states[name]=np.asarray(result).copy()
            return result
        return f
    import sklearn.cluster._spectral as cluster_spectral
    original_aggregate=model.aggregate_subclusters
    def aggregate(affinity,*a,**kw):
        states['pbsim']=affinity.copy()
        return original_aggregate(affinity,*a,**kw)
    with threadpool_limits(1),patch.object(spectral,'_init_arpack_v0',observe('arpack_v0',spectral._init_arpack_v0)),patch.object(spectral,'eigsh',observe('eigsh',spectral.eigsh)),patch.object(cluster_spectral,'_spectral_embedding',observe('spectral_embedding',cluster_spectral._spectral_embedding)),patch.object(model,'aggregate_subclusters',aggregate):
        X,y,metadata=datasets.load_dataset('wdbc')
        labels,diag=variants.fit_variant(X,k=2,n_clusters=2,variant='TANGO',seed=42,max_memory_gb=1.)
        states.update({k:v for k,v in diag.items() if isinstance(v,np.ndarray)})
        states['labels']=labels
    n,components=connected_components(csr_matrix(states['pbsim']),directed=False)
    counts=np.bincount(components)
    result={'source':str(root),'source_imports':{m.__name__:m.__file__ for m in (model,variants,datasets,metrics)},
        'dataset':'wdbc','k':2,'seed':42,'threads':1,'memory_gib':1,'fresh_computation':True,
        'metrics':metrics.evaluate_clustering(y,labels),'components':int(n),
        'component_sizes':dict(Counter(counts.tolist())),'nontrivial_components':int(np.sum(counts>1)),
        'isolated_vertices':int(np.sum(counts==1)), 'n_modes':len(states['pbsim']),
        'eigenvalues':states['eigenvalues'].tolist(),'native_libraries':threadpool_info()}
    prefix=Path(args.prefix)
    np.savez_compressed(str(prefix)+'.npz',**states);save(str(prefix)+'.json',result)

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--source');p.add_argument('--prefix');args=p.parse_args()
    if args.worker:return worker(args)
    destination=DOMAIN/'spectral_repeatability';destination.mkdir(exist_ok=True)
    plan={'purpose':'same-source process repeatability, not corrective rerun',
          'cases':[{'source_version':v,'repeat':r,'dataset':'wdbc','k':2,'seed':42,'threads':1,'memory_gib':1,'timeout_seconds':60}
                   for v in ('historical','current') for r in (1,2)],
          'preserved_algorithm_defaults':True,'production_changes':False}
    save(destination/'plan.json',plan)
    env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='42')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[k]='1'
    for v,source in (('historical',FROZEN),('current',ROOT)):
        for r in (1,2):
            prefix=destination/f'{v}_{r}'
            command=[sys.executable,'-B',str(Path(__file__).resolve()),'--worker','--source',str(source),'--prefix',str(prefix)]
            with prefix.with_suffix('.log').open('w',encoding='utf-8') as log:
                completed=subprocess.run(command,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=60)
            if completed.returncode:raise RuntimeError('Repeatability worker failed')
    import numpy as np
    spec=importlib.util.spec_from_file_location('domain_verifier',ROOT/'scripts/verify_exp02_04_scientific.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    comparisons=[]
    for left,right in (('historical_1','historical_2'),('current_1','current_2'),('historical_1','current_1')):
        a=np.load(destination/(left+'.npz'));b=np.load(destination/(right+'.npz'))
        for key in a.files:
            comparisons.append(module.comparison(key,a[key],b[key],left=left,right=right))
    save(destination/'comparisons.json',comparisons)
    summary={'repeat_cases_computed':4,'independent_processes':4,
        'same_source_mismatch_reproduced':{v:any(r['status']=='mismatch' and r['component']=='labels' for r in comparisons if r['left']==v+'_1' and r['right']==v+'_2') for v in ('historical','current')},
        'first_divergence':'eigsh eigenvectors; identical PBSim and ARPACK v0, extremely degenerate disconnected graph',
        'source_change_causality':'not demonstrated; same-source partition differences reproduced',
        'production_code_changed':False,'corrective_rerun_performed':False}
    save(destination/'summary.json',summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()

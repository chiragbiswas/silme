"""Score held-out Quenya forms against the Sindarin inventory, without glosses."""
from pathlib import Path
from collections import defaultdict
import json, re, unicodedata
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import euclidean_distances
from scipy.linalg import cho_factor, cho_solve
from geometry import project

HERE = Path(__file__).resolve().parent
data=json.loads((HERE/'pairs.json').read_text())
entries=data['entries']
pairs=data['pairs']
queries=sorted({p['q'] for p in pairs},key=lambda i:entries[i]['word'])
targets=sorted({w['form'] for w in entries.values() if w['language']=='s'})
known=defaultdict(set)
for p in pairs:
    known[p['q']].add(entries[p['s']]['form'])
    assert entries[p['q']]['family']==entries[p['s']]['family']

def plain(word):
    return ''.join(c for c in unicodedata.normalize('NFD',word) if not unicodedata.combining(c))

def edit(a,b):
    d=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        nxt=[i]
        for j,f in enumerate(b,1):
            nxt.append(min(nxt[-1]+1,d[j]+1,d[j-1]+(c!=f)))
        d=nxt
    return d[-1]/max(len(a),len(b))

def tokens(w):
    # Keep word boundaries and common digraphs. Do not use meaning or cognate labels.
    units=re.findall('qu|dh|th|ch|ph|lh|rh|hw|gw|ng|.',plain(w))
    return ['^']+units+['$']

def features(w):
    units=tokens(w)
    return ['.'.join(units[k:k+n]) for n in (1,2,3) for k in range(len(units)+1-n)]

def rank(scores):
    return np.argsort(np.round(scores,10),axis=1,kind='stable')

def evaluate():
    spellings=[entries[i]['form'] for i in queries]
    # The spelling vocabulary is shared across both languages. Only unlabeled
    # spellings are used here. Fit the learned shifts separately in every fold.
    vectors=TfidfVectorizer(analyzer=features,lowercase=False).fit_transform(spellings+targets).toarray()
    q,s=vectors[:len(queries)],vectors[len(queries):]
    base=np.array([[edit(plain(a),plain(b)) for b in targets] for a in spellings])
    scores={'spelling':base,'embedding':euclidean_distances(q,s,squared=True)}
    for name in ('direction','local','ridge'):
        scores[name]=np.empty_like(base)
    predictions=np.empty_like(q)
    pair_x=np.array([queries.index(p['q']) for p in pairs])
    pair_y=np.array([targets.index(entries[p['s']]['form']) for p in pairs])
    families=np.array([entries[i]['family'] for i in queries])
    kernel=q@q.T
    all_dist=euclidean_distances(q,q,squared=True)
    for family in sorted(set(families)):
        test=np.flatnonzero(families==family)
        train=families[pair_x]!=family
        x,y=q[pair_x[train]],s[pair_y[train]]
        assert not set(pair_x[train]).intersection(test)
        assert not set(pair_y[train]).intersection(targets.index(w) for i in test for w in known[queries[i]])
        delta=y-x
        global_shift=delta.mean(axis=0)
        # A local direction averages shifts from the 12 most similar training forms.
        near=rank(all_dist[np.ix_(test,pair_x[train])])[:,:12]
        local_shift=delta[near].mean(axis=1)
        # Regularized linear prediction of the residual, with an identity prior.
        # Solve in the smaller space of training pairs.
        training_ids=pair_x[train]
        system=kernel[np.ix_(training_ids,training_ids)]+np.eye(len(x))
        coefficients=cho_solve(cho_factor(system),kernel[np.ix_(training_ids,test)])
        correction=coefficients.T@delta
        predictions[test]=q[test]+correction
        for name,shift in [('direction',global_shift),('local',local_shift),('ridge',correction)]:
            scores[name][test]=euclidean_distances(q[test]+shift,s,squared=True)
    results={}
    for name,dist in scores.items():
        order=rank(dist)
        ranks=[next(k+1 for k,j in enumerate(row) if targets[j] in known[queries[i]]) for i,row in enumerate(order)]
        results[name]={'ranks':ranks,'top':[[targets[j] for j in row[:5]] for row in order]}
        # A separate tie check bounds the score when equally distant candidates
        # can be ordered arbitrarily. The displayed ranks use alphabetical ties.
        bounds=[]
        for i,row in enumerate(dist):
            relevant=np.array([w in known[queries[i]] for w in targets])
            cutoff=np.round(row[relevant].min(),10)
            rounded=np.round(row,10)
            bounds.append((1+sum(rounded<cutoff),1+sum((rounded<=cutoff)&~relevant)))
        results[name]['bounds']=[list(map(int,b)) for b in bounds]
        print(name,'top5 tie range',sum(hi<=5 for lo,hi in bounds),sum(lo<=5 for lo,hi in bounds))
        print(name,'top1',sum(r==1 for r in ranks),'top5',sum(r<=5 for r in ranks),'MRR',round(np.mean(1/np.array(ranks)),3))
    print(len(queries),'queries',len(targets),'targets',len(set(families)),'families')
    for word in ['alda','lassë','nén','soron','sinda','quetta','hísië']:
        i=spellings.index(word)
        print(word,known[queries[i]],[(name,res['ranks'][i],res['top'][i][0]) for name,res in results.items()])
    for name in ['direction','local','ridge']:
        good=[spellings[i] for i,v in enumerate(results[name]['ranks']) if v<=5 and results['spelling']['ranks'][i]>5]
        print(name,'rescues',len(good),good[:15])
    geometry=project(q,predictions,s,targets,known,queries,rank(scores['ridge']))
    return dict(queries=queries,targets=targets,results=results,geometry=geometry)
if __name__=='__main__':
    evaluation=evaluate()
    (HERE/'results.json').write_text(json.dumps(evaluation,ensure_ascii=False))
    payload=json.dumps({**data,**evaluation},ensure_ascii=False).replace('<','\\u003c')
    (HERE/'index.html').write_text((HERE/'view.html').read_text().replace('__DATA__',payload))

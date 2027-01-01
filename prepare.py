import json,re,random,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
from analysis import analyze, K
data=json.load((root/'data.json').open())
rows=data['rows']
def features(w):
    # Written form proxy. Retain diaereses when splitting diphthongs.
    tokens=re.findall('qu|ai|au|eu|iu|oi|ui|.',w)
    vowels='aeiouáéíóúäëïöü'
    vowel=[t[0] in vowels and t!='qu' for t in tokens]
    n=sum(vowel)
    clusters=sum(not x and not y for x,y in zip(vowel,vowel[1:]))
    long=sum(t in 'áéíóú' for t in tokens)
    dip=sum(len(t)>1 and t!='qu' for t in tokens)
    doubled=sum(x==y and x[0] not in vowels for x,y in zip(tokens,tokens[1:]))
    ending=tokens[-1].translate(str.maketrans('áéíóúäëïöü','aeiouaeiou'))
    if ending not in 'aeiou':ending='C'
    row=dict(syllables=n,long=long,dip=dip,clusters=clusters,double=doubled,end=ending)
    vector=[n,len(tokens),long,dip,clusters,doubled,not vowel[0],sum(t in 'lr' for t in tokens),sum(t in 'mn' for t in tokens)]
    return row,vector+[1.6*(ending==e) for e in 'aeiouC']
vectors=[]
for row in rows:
    row['sound'],v=features(row['w'])
    vectors.append(v)
for j,col in enumerate(zip(*vectors)):
    if j<9:
        mean=statistics.mean(col)
        std=max(statistics.pstdev(col),.55)
        for v in vectors:v[j]=round((v[j]-mean)/std,3)
def dist(a,b):return sum((x-y)**2 for x,y in zip(a,b))
def cluster(k):
    centers=[random.choice(vectors)]
    while len(centers)<k:
        centers.append(random.choices(vectors,weights=[min(dist(v,c) for c in centers) for v in vectors])[0])
    for _ in range(40):
        labels=[min(range(k),key=lambda i:dist(v,centers[i])) for v in vectors]
        updated=[[statistics.mean(col) for col in zip(*(v for v,l in zip(vectors,labels) if l==i))] for i in range(k)]
        if centers==updated:break
        centers=updated
    return sum(dist(v,centers[l]) for v,l in zip(vectors,labels)),labels
random.seed(94)
_,labels=min(cluster(10) for _ in range(50))
for j,(r,l) in enumerate(zip(rows,labels)):
    r['s']=l
    r['v']=vectors[j]
    r['near']=sorted([i for i in range(len(rows)) if i!=j],key=lambda i:dist(vectors[j],vectors[i]))[:K]
    r['sem']=sorted([i for i in range(len(rows)) if i!=j and rows[i]['c']==r['c']],key=lambda i:(rows[i]['p']!=r['p'],abs(i-j)))[:K]
data['results'] = analyze(rows, data['families'])
print(data['results'])
json.dump(data,(root/'processed.json').open('w'),ensure_ascii=False)

template=(root/'map.html').read_text()
(root/'index.html').write_text(template.replace('__DATA__',json.dumps(data,ensure_ascii=False)))

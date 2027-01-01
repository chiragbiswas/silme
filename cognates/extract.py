"""Extract late-period Quenya–Sindarin links from Eldamo 0.8.14."""
from collections import defaultdict
from pathlib import Path
from itertools import product
import json, re, sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
SOURCE = "https://raw.githubusercontent.com/pfstrack/eldamo/35c48268993dcab6365c731d7b04883f3166a644/src/data/eldamo-data.xml"

def extract(path):
    xml = ET.parse(path)
    words = [w for w in xml.findall('.//word') if w.get('l') in ('q','s','p')]
    by_key = {(w.get('l'), w.get('v')): w for w in words}
    by_ref = {r.get('source'): w for w in words for r in w.findall('ref')}
    def links(w, relation):
        for link in w.findall(relation):
            target = by_key.get((link.get('l'), link.get('v')))
            if target is not None:
                yield target
        for link in w.findall('ref/'+relation):
            target = by_ref.get(link.get('source'))
            if target is not None:
                yield target

    def valid(w):
        return (w.get('l') in ('q','s') and w.get('speech') in ('n','adj','vb','adv')
                and not w.get('mark') and w.get('page-id') and w.get('gloss')
                and w.find('ref') is not None and not w.get('gloss').startswith(('*','?'))
                and re.fullmatch(r'[a-záéíóúâêîôûŷäëïöüñþð]+(?:\([a-z]+\))?[-]?[¹²³⁴⁵]?',w.get('v')))
    selected = {w for w in words if valid(w)}
    ids = {w:w.get('page-id') for w in words}
    parent = {w:w for w in words}
    def find(w):
        while parent[w] != w:
            parent[w] = parent[parent[w]]
            w = parent[w]
        return w
    def join(a,b):
        a,b=find(a),find(b)
        if a!=b:
            parent[b]=a
    ancestor = defaultdict(set)
    parents = defaultdict(set)
    evidence = defaultdict(set)
    for w in words:
        for a in links(w,'deriv'):
            if a.get('l')=='p':
                join(w,a)
                parents[w].add(a)
                if w in selected and a.get('speech')!='root':
                    ancestor[a].add(w)
        for a in links(w,'cognate'):
            join(w,a)
            if w in selected and a in selected and w.get('l')!=a.get('l'):
                pair = (w,a) if w.get('l')=='q' else (a,w)
                evidence[pair].add('cognate')
    for a, descendants in ancestor.items():
        for q,s in product([w for w in descendants if w.get('l')=='q'],
                           [w for w in descendants if w.get('l')=='s']):
            evidence[q,s].add(a.get('v'))
    # Keep spelling variants and homographs together across train/test splits.
    def form(w):
        return re.sub('[¹²³⁴⁵()\-]','',w.get('v'))
    copies = {}
    for w in words:
        if w in selected:
            key = (w.get('l'),form(w))
            if key in copies:
                join(w,copies[key])
            copies[key]=w
    entries = {ids[w]:dict(word=w.get('v'),form=form(w),gloss=w.get('gloss').split(';')[0],
                           language=w.get('l'),speech=w.get('speech'),family=ids[find(w)])
               for w in words if w in selected}
    def primitive_ancestors(w):
        found=set()
        todo=list(parents[w])
        while todo:
            node=todo.pop()
            if node not in found:
                found.add(node)
                todo.extend(parents[node])
        return found
    pairs=[]
    for (q,s),ev in evidence.items():
        shared=primitive_ancestors(q) & primitive_ancestors(s)
        if not shared:
            continue
        roots=sorted(node.get('v') for node in shared if node.get('speech')=='root')
        forms=sorted(node.get('v') for node in shared if node.get('speech')!='root')
        pairs.append(dict(q=ids[q],s=ids[s],evidence=sorted(ev),roots=roots,ancestors=forms))
    pairs.sort(key=lambda pair:(entries[pair['q']]['form'], entries[pair['s']]['form']))
    return dict(source=SOURCE,version=xml.getroot().get('version'),entries=entries,pairs=pairs)
if __name__=='__main__':
    data=extract(sys.argv[1])
    (HERE/'pairs.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    entries=data['entries']
    print(len(entries),len(data['pairs']),len(set(entries[p['q']]['family'] for p in data['pairs'])))
    print('Direct primitive link',sum(bool(p['ancestors']) for p in data['pairs']))
    print('Shared roots',sum(bool(p['roots']) for p in data['pairs']))

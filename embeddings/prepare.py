"""Generate the offline Quenya feature explorer from the pinned Eldamo XML."""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = 'https://raw.githubusercontent.com/pfstrack/eldamo/35c48268993dcab6365c731d7b04883f3166a644/src/data/eldamo-data.xml'
PARTS = {'n': 'noun', 'vb': 'verb', 'adj': 'adjective', 'adv': 'adverb'}
SOUND = ['Syllable nuclei', 'Sound units', 'Long vowels', 'Diphthongs', 'Consonant clusters',
         'Doubled consonants', 'Vowel onset', 'Vowel ending', 'Nasals', 'Liquids', 'Fricatives',
         'Stops', 'A vowels', 'E vowels', 'I vowels', 'O vowels', 'U vowels']

def sound(word):
    spelling = re.sub(r'[¹²³⁴⁵()\-]', '', word)
    units = re.findall('qu|ai|au|eu|iu|oi|ui|[hw]l|hr|hy|hw|ty|ly|ny|ry|.', spelling)
    vowels = 'aeiouáéíóúäëïöü'
    nuclei = [u[0] in vowels for u in units]
    base = spelling.translate(str.maketrans('áéíóúäëïöü','aeiouaeiou'))
    return [sum(nuclei), len(units), sum(c in 'áéíóú' for c in spelling),
            sum(len(u)==2 and u[0] in vowels for u in units),
            sum(not a and not b for a,b in zip(nuclei,nuclei[1:])),
            sum(a==b and a[0] not in vowels for a,b in zip(units,units[1:])),
            int(nuclei[0]), int(nuclei[-1]), sum(u[0] in 'mnñ' for u in units),
            sum(u in ('l','r','hl','hr','ly','ry') for u in units),
            sum(u[0] in 'fshvþð' for u in units),
            sum(u[0] in 'ptckqbdg' for u in units),
            *[base.count(c) - (spelling.count('qu') if c=='u' else 0) for c in 'aeiou']]

def extract(xml_path):
    xml = ET.parse(xml_path)
    words = [w for w in xml.findall('.//word') if w.get('l') in ('p','q')]
    lookup = {(w.get('l'), w.get('v')):w for w in words}
    refs = {r.get('source'):w for w in words for r in w.findall('ref')}
    categories = {c.get('id'):c.get('label') for c in xml.findall('.//cat')}
    domains = {c.get('id'):c.get('label') for c in xml.findall('.//cat-group')}
    def roots(w):
        pending = [w]
        seen = set()
        found = set()
        while pending:
            item = pending.pop()
            if item in seen or item is None:
                continue
            seen.add(item)
            if item.get('l')=='p' and item.get('speech')=='root':
                found.add(item.get('v'))
            pending.extend(lookup.get((a.get('l'),a.get('v'))) for a in item.findall('deriv') if a.get('l')=='p')
            for a in item.findall('ref/deriv'):
                parent = refs.get(a.get('source'))
                if parent is not None and parent.get('l')=='p':
                    pending.append(parent)
        return sorted(found)
    rows = []
    eligible = 0
    for w in words:
        word, category = w.get('v'), w.get('cat')
        if (w.get('l')!='q' or w.get('speech') not in PARTS or w.get('mark') or
            not w.get('page-id') or not w.get('gloss') or w.find('ref') is None or
            w.get('gloss').startswith(('*','?')) or category not in categories or
            not re.fullmatch(r'[a-záéíóúâêîôûŷäëïöüñþð]+(?:\([a-z]+\))?-?[¹²³⁴⁵]?',word)):
            continue
        eligible += 1
        ancestry = roots(w)
        if not ancestry:
            continue
        rows.append(dict(w=word, gloss=w.get('gloss').split(';')[0], id=w.get('page-id'),
                         domain=domains[category.split('_')[0]], category=categories[category],
                         code=category, pos=PARTS[w.get('speech')], roots=ancestry, sound=sound(word)))
    rows.sort(key=lambda w:w['w'])
    assert len({w['id'] for w in rows})==len(rows)
    assert all(len(w['sound'])==len(SOUND) for w in rows)
    return dict(rows=rows, eligible=eligible, sound=SOUND, source=SOURCE, version=xml.getroot().get('version'))

if __name__=='__main__':
    data = extract(sys.argv[1])
    print(len(data['rows']),data['eligible'])
    (HERE/'words.json').write_text(json.dumps(data,ensure_ascii=False))

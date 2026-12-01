"""
Review 3: documented, reproducible literature search for the audit (Appendix sec:audit).

Database: OpenAlex (https://api.openalex.org), which indexes Crossref, PubMed, arXiv and institutional repositories.
Fields: title and abstract. Dates: 2015-01-01 (gradient reversal) to the search date. No language or type filter.
Three blocks, all required (AND), terms within a block OR'ed:
  A  adversarial objective:  adversarial, "gradient reversal", discriminator
  B  sensing modality:       wearable, accelerometer, inertial, IMU, gyroscope, "activity recognition", smartwatch,
                             smartphone sensor(s), physiological, ECG, EMG, EDA, PPG
  C  invariance / nuisance:  invariant, invariance, subject-independent, user-independent, cross-subject, cross-user,
                             cross-person, cross-device, cross-position, privacy, identity, re-identification,
                             disentangle(d|ment), "domain generalization/generalisation", nuisance, sensitive attribute
Every response is saved verbatim (raw/), so the screening can be rerun on the same records.

    python openalex_search.py            -> raw/*.json, records.csv
"""
import csv
import datetime
import json
import os
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, 'raw')
os.makedirs(RAW, exist_ok=True)

A = ['adversarial', '"gradient reversal"', 'discriminator']
B = ['wearable', 'wearables', 'accelerometer', 'accelerometers', 'inertial', 'IMU', 'gyroscope', '"activity recognition"',
     'smartwatch', '"smartphone sensor"', '"smartphone sensors"', 'physiological', 'ECG', 'EMG', 'EDA', 'PPG']
C = ['invariant', 'invariance', '"subject-independent"', '"user-independent"', '"cross-subject"', '"cross-user"',
     '"cross-person"', '"cross-device"', '"cross-position"', 'privacy', 'identity', '"re-identification"', 'disentangled',
     'disentanglement', '"domain generalization"', '"domain generalisation"', 'nuisance', '"sensitive attribute"']


def block(terms):
    return '(' + ' OR '.join(terms) + ')'


QUERY = ' AND '.join(block(x) for x in (A, B, C))
TODAY = datetime.date.today().isoformat()
FILTER = f'title_and_abstract.search:{QUERY},from_publication_date:2015-01-01,to_publication_date:{TODAY}'
SELECT = 'id,doi,title,publication_year,publication_date,type,primary_location,abstract_inverted_index,ids,open_access'


def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'literature-audit-script/1.0'})
    for k in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode('utf-8'))
        except Exception as e:  # noqa: BLE001
            if k == 4:
                raise
            time.sleep(5 * (k + 1))


def abstract(inv):
    if not inv:
        return ''
    pos = {}
    for w, ps in inv.items():
        for p in ps:
            pos[p] = w
    return ' '.join(pos[i] for i in sorted(pos))


def main():
    # page= paging (no API key needed below 10,000 results), sorted by date; duplicates across pages removed by id
    more, page, rows = True, 0, []
    while more:
        page += 1
        q = urllib.parse.urlencode({'filter': FILTER, 'per-page': 200, 'page': page, 'sort': 'publication_date:asc',
                                    'select': SELECT})
        d = get('https://api.openalex.org/works?' + q)
        json.dump(d, open(os.path.join(RAW, f'page_{page:03d}.json'), 'w', encoding='utf-8'))
        for w in d['results']:
            loc = w.get('primary_location') or {}
            src = (loc.get('source') or {}).get('display_name', '')
            rows.append(dict(openalex=w['id'], doi=w.get('doi') or '', year=w.get('publication_year'),
                             type=w.get('type'), venue=src, title=(w.get('title') or '').replace('\n', ' '),
                             arxiv=(w.get('ids') or {}).get('arxiv', '') if isinstance(w.get('ids'), dict) else '',
                             oa_url=(w.get('open_access') or {}).get('oa_url') or '',
                             abstract=abstract(w.get('abstract_inverted_index'))))
        more = len(d['results']) == 200
        if page == 1:
            print('total reported by OpenAlex:', d['meta'].get('count'))
        time.sleep(1.5)
    seen = set()
    rows = [r for r in rows if not (r['openalex'] in seen or seen.add(r['openalex']))]
    with open(os.path.join(HERE, 'records.csv'), 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    json.dump(dict(date=TODAY, database='OpenAlex', fields='title_and_abstract', filter=FILTER, n=len(rows)),
              open(os.path.join(HERE, 'search_log.json'), 'w'), indent=1)
    print('records saved:', len(rows), 'pages', page)


if __name__ == '__main__':
    main()

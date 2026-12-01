"""Stage 0 of screening: documented automatic exclusions, then a title list for manual title screening.
Automatic exclusion (applied to title + abstract, case-insensitive), each recorded with its reason:
  R1 EEG / brain-computer interface only: an EEG/BCI/brain term and no inertial or wearable term.
  R2 no abstract and no sensing term in the title (cannot be screened at title/abstract level) -> kept for title screen.
Everything else goes to manual title screening (titles_for_screening.txt)."""
import csv
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, 'records.csv'), encoding='utf-8')))
EEG = re.compile(r'\b(eeg|electroencephalo\w*|brain[- ]computer|bci|brain signals?|motor imagery|fnirs|meg)\b', re.I)
INERTIAL = re.compile(r'\b(wearable\w*|acceleromet\w*|inertial|imu\w*|gyroscop\w*|activity recognition|smartwatch\w*|'
                      r'smartphone\w*|wrist|gait|har)\b', re.I)
out = []
for i, r in enumerate(rows):
    text = r['title'] + ' ' + r['abstract']
    if EEG.search(text) and not INERTIAL.search(text):
        r['stage0'] = 'exclude R1 EEG/BCI only'
    else:
        r['stage0'] = 'title screen'
    r['idx'] = i
    out.append(r)
with open(os.path.join(HERE, 'screening_stage0.csv'), 'w', newline='', encoding='utf-8') as f:
    wr = csv.DictWriter(f, fieldnames=['idx', 'stage0', 'openalex', 'doi', 'year', 'type', 'venue', 'title', 'arxiv', 'oa_url',
                                       'abstract'])
    wr.writeheader()
    wr.writerows(out)
keep = [r for r in out if r['stage0'] == 'title screen']
with open(os.path.join(HERE, 'titles_for_screening.txt'), 'w', encoding='utf-8') as f:
    for r in keep:
        f.write(f"{r['idx']}|{r['year']}|{r['title'][:150]}\n")
print('records', len(out), 'R1 excluded', len(out) - len(keep), 'to title screen', len(keep))

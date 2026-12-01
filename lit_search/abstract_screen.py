"""Stage 2 (abstract screen) decisions, one screener, with the reason for every exclusion.

Eligibility (all required):
  I1 data from wearable/body-worn inertial sensors or body-worn physiological sensors (ECG, EMG, PPG/BVP, EDA, respiration,
     skin temperature, piezo); not EEG/BCI-only, radar, WiFi/RF, video, ambient sensors, speech or animals;
  I2 an encoder (or data transformation) trained with an adversarial / discriminator objective (gradient reversal, min-max,
     domain or attribute discriminator) aimed at a nuisance variable: subject/user identity, device, sensor position or
     posture, session, a sensitive attribute, or the data source when sources are the domains;
  I3 domain generalisation or privacy, i.e. the representation itself is claimed invariant / independent / private.
Exclusion codes:
  E1 modality out of scope
  E2 no adversarial objective against a nuisance variable (GAN data synthesis or augmentation, adversarial examples or
     perturbations against a fixed classifier, robustness to adversarial attacks, feature selection, contrastive or
     federated methods without an adversary, attack studies, reviews)
  E3 transfer only: unsupervised / semi-supervised / source-free domain adaptation to a target domain whose unlabelled data
     are used in training, evaluated by target accuracy (as in the original audit, these measure transfer directly)
  DUP duplicate record of the same study (conference/journal/thesis versions or repeated records)
  NOABS no abstract and the title does not indicate an adversarial objective
Records with no abstract whose title indicates an adversarial objective, and records whose modality or setting is unclear,
go to full-text assessment (FT).
"""
import csv
import os

INCLUDE = [45, 68, 136, 163, 168, 170, 183, 189, 211, 213, 220, 245, 260, 274, 278, 303, 366, 368, 402, 415, 436, 447, 449,
           513, 517, 540, 556, 624, 663, 721, 751, 785, 808, 874, 877, 890, 908, 919, 920, 925, 937, 1004, 1016, 1180, 1324,
           1398, 1445, 1501, 1507, 1524, 1543, 1552]
FT_UNCLEAR = [233, 301, 358, 587, 689, 723, 724, 749, 875, 948, 951, 1039, 1178, 1261, 1458, 1465, 1493]
DUP = {137: 136, 277: 183, 369: 368, 981: 908, 1032: 884, 1033: 884, 1121: 884, 90: 57}
E1 = [122, 225, 323, 360]
E3 = [178, 191, 202, 242, 262, 276, 287, 305, 316, 320, 330, 355, 416, 418, 429, 474, 506, 550, 596, 598, 602, 635, 650, 676,
      722, 752, 775, 804, 865, 966, 994, 1038, 1115, 1199, 1240, 1247, 1290, 1331, 1389, 1392, 1421, 1457, 1474, 1591]
E2 = [57, 89, 107, 117, 174, 235, 244, 294, 315, 326, 370, 390, 399, 405, 414, 524, 526, 534, 576, 583, 606, 664, 678, 691,
      695, 730, 735, 772, 876, 884, 933, 936, 938, 959, 1056, 1198, 1306, 1307, 1314, 1325, 1335, 1340, 1440, 1444, 1467,
      1577, 1613]
NOABS = [145, 186, 327, 652, 669, 672, 912, 1023, 1081, 1159, 1205, 1399, 1430, 1566, 1573, 1614]

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, 'screening_stage1.csv'), encoding='utf-8')))
to_screen = {int(r['idx']) for r in rows if r['stage1'] == 'abstract screen'}
lab = {}
for k in INCLUDE:
    lab[k] = 'full text: include at abstract'
for k in FT_UNCLEAR:
    lab[k] = 'full text: unclear or no abstract'
for k, v in DUP.items():
    lab[k] = f'DUP of {v}'
for code, ks in (('E1', E1), ('E2', E2), ('E3', E3), ('NOABS', NOABS)):
    for k in ks:
        assert k not in lab, (k, lab[k], code)
        lab[k] = code
missing = sorted(to_screen - set(lab))
extra = sorted(set(lab) - to_screen)
assert not missing and not extra, (missing, extra)
for r in rows:
    r['stage2'] = lab.get(int(r['idx']), '')
with open(os.path.join(HERE, 'screening_stage2.csv'), 'w', newline='', encoding='utf-8') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
import collections
print(collections.Counter(v.split(':')[0] if v.startswith('full') else v.split(' ')[0] for v in lab.values()))
ft = [r for r in rows if r['stage2'].startswith('full text')]
with open(os.path.join(HERE, 'fulltext_candidates.csv'), 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['idx', 'year', 'title', 'doi', 'arxiv', 'oa_url', 'stage2'])
    for r in ft:
        wr.writerow([r['idx'], r['year'], r['title'], r['doi'], r['arxiv'], r['oa_url'], r['stage2']])
print('full-text candidates', len(ft), 'with an OA url', sum(bool(r['oa_url']) for r in ft))

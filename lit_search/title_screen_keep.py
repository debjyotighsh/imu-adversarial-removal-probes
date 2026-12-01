"""Stage 1 (title screen) decisions: record indices kept for abstract screening. Every other record that reached the
title screen is excluded at title level (clearly outside the topic: other modalities, GAN data synthesis, adversarial
attacks, security/cryptography, biology, humanities, etc.). Liberal: kept whenever a title could plausibly meet the criteria."""
import csv
import os

KEEP = [45, 57, 68, 89, 90, 107, 117, 122, 136, 137, 145, 163, 168, 170, 174, 178, 183, 186, 189, 191, 202, 211, 213, 220,
        225, 233, 235, 242, 244, 245, 260, 262, 274, 276, 277, 278, 287, 294, 301, 303, 305, 315, 316, 320, 323, 326, 327,
        330, 355, 358, 360, 366, 368, 369, 370, 390,
        399, 402, 405, 414, 415, 416, 418, 429, 436, 447, 449, 474, 506, 513, 517, 524, 526, 534, 540, 550, 556, 576, 583,
        587, 596, 598, 602, 606, 624, 635, 650, 652, 663, 664, 669, 672, 676, 678, 689, 691, 695, 721, 722, 723, 724, 730,
        735, 749, 751, 752, 772, 775, 785,
        804, 808, 865, 874, 875, 876, 877, 884, 890, 908, 912, 919, 920, 925, 933, 936, 937, 938, 948, 951, 959, 966, 981,
        994, 1004, 1016, 1023, 1032, 1033, 1038, 1039, 1056, 1081, 1115, 1121, 1159, 1178, 1180, 1198, 1199, 1205,
        1240, 1247, 1261, 1290, 1306, 1307, 1314, 1324, 1325, 1331, 1335, 1340, 1389, 1392, 1398, 1399, 1421, 1430, 1440,
        1444, 1445, 1457, 1458, 1465, 1467, 1474, 1493, 1501, 1507, 1524, 1543, 1552, 1566, 1573, 1577, 1591, 1613, 1614]
EEG_TITLE = {1544}  # EEG-only by title although the abstract mentions "wearable": excluded as out of scope (R1)

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, 'screening_stage0.csv'), encoding='utf-8')))
by = {int(r['idx']): r for r in rows}
assert len(set(KEEP)) == len(KEEP) and all(by[k]['stage0'] == 'title screen' for k in KEEP)
for r in rows:
    i = int(r['idx'])
    if r['stage0'] != 'title screen':
        r['stage1'] = ''
    elif i in EEG_TITLE:
        r['stage1'] = 'exclude title: EEG only'
    else:
        r['stage1'] = 'abstract screen' if i in KEEP else 'exclude title'
with open(os.path.join(HERE, 'screening_stage1.csv'), 'w', newline='', encoding='utf-8') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
with open(os.path.join(HERE, 'abstracts_for_screening.txt'), 'w', encoding='utf-8') as f:
    for k in KEEP:
        r = by[k]
        a = r['abstract'] or '(no abstract in OpenAlex)'
        f.write(f"### {k} | {r['year']} | {r['title'][:160]}\n{a[:1100]}\n\n")
print('kept for abstract screen', len(KEEP), 'title-excluded', sum(r['stage1'].startswith('exclude') for r in rows))

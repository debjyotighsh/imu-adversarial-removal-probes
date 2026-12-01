"""Stage 3 (full text). Full texts were sought through open copies only (arXiv, repositories, publisher open access);
no sign-in, paywall or bot-check was bypassed. Eight records were classified from full text in the original audit and are
carried over. Every decision is listed with its basis. Writes fulltext_assessment.csv and prisma_counts.json.

Probe = after training, a freshly initialised classifier fitted to the frozen representation (or to the sanitised output)
to predict the nuisance variable, with its accuracy reported."""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
# idx: (decision, probe, motivation, basis)
A = {
    68: ('include', 'YES', 'privacy', 'original audit (full text)'),
    45: ('merge with 68', 'YES', 'privacy', 'journal version of 68; user classifiers LR/MLP50/MLP800 fitted to the learned features'),
    436: ('include', 'YES', 'privacy', 'original audit (full text): extraction networks trained afterwards on masked data'),
    220: ('include', 'YES', 'privacy', 'full text: verifier and classifier re-trained on the privatised features (Sec. 3-4)'),
    556: ('include', 'NO', 'privacy', 'full text: attacker pre-trained on raw data, applied unchanged (Sec. 7.2.1)'),
    170: ('include', 'NO', 'generalisation', 'original audit: in-training adversary accuracy 71% -> 8%'),
    366: ('include', 'NO', 'generalisation', 'original audit'),
    449: ('include', 'NO', 'generalisation', 'original audit'),
    808: ('include', 'NO', 'generalisation', 'original audit'),
    136: ('include', 'NO', 'generalisation', 'original audit: downstream F1 and t-SNE'),
    663: ('include', 'UNCLASSIFIABLE', 'generalisation', 'original audit'),
    213: ('include', 'NO', 'generalisation', 'full text: in-training adversary accuracy (Table I)'),
    260: ('include', 'NO', 'generalisation', 'full text: in-training adversary/nuisance accuracies (Table III)'),
    689: ('include', 'NO', 'generalisation', 'full text: user discriminator with GRL; target accuracy only'),
    1524: ('include', 'NO', 'generalisation', 'full text: user discriminator with GRL; loss-accuracy correlation only'),
    447: ('include', 'NO', 'generalisation', 'full text: DANN over participants; t-SNE only'),
    785: ('include', 'NO', 'generalisation', 'full text: GRL subject classifier; t-SNE and DBI'),
    874: ('include', 'NO', 'generalisation', 'full text: DANN over subjects; ablation of task error only'),
    951: ('include', 'NO', 'generalisation', 'full text: identity adversary via GRL (PPG); task AUROC only'),
    1324: ('include', 'NO', 'generalisation', 'full text: GRL subject head; t-SNE only'),
    245: ('include', 'NO', 'generalisation', 'full text: domain-adversarial over data sources; task metric only'),
    303: ('include', 'NO', 'generalisation', 'full text: GRL dataset classifier; challenge metric only'),
    919: ('include', 'NO', 'generalisation', 'full text: DANN over datasets; challenge score only'),
    920: ('include', 'NO', 'generalisation', 'full text: domain head predicting dataset source; challenge score only'),
    233: ('exclude E2/E3', '', '', 'full text: GAN synthesis with unlabelled target-subject data; no nuisance adversary'),
    368: ('exclude E2', '', '', 'full text: adversary predicts activity on a redundant branch, not a nuisance variable'),
    1180: ('exclude E3', '', '', 'full text: adversarial loss uses target-subject data'),
    749: ('exclude E1', '', '', 'full text: polysomnography dominated by EEG (ISRUC-S3)'),
}
rows = list(csv.DictReader(open(os.path.join(HERE, 'fulltext_candidates.csv'), encoding='utf-8')))
out = []
for r in rows:
    k = int(r['idx'])
    if k in A:
        d, p, mot, basis = A[k]
    else:
        d, p, mot, basis = 'not retrieved', '', '', 'no open full text reachable (paywall, login or bot check); eligible at abstract level'
    out.append(dict(idx=k, year=r['year'], title=r['title'], doi=r['doi'], decision=d, probe=p, motivation=mot, basis=basis))
assert set(A) <= {o['idx'] for o in out}
with open(os.path.join(HERE, 'fulltext_assessment.csv'), 'w', newline='', encoding='utf-8') as f:
    wr = csv.DictWriter(f, fieldnames=list(out[0]))
    wr.writeheader()
    wr.writerows(out)
inc = [o for o in out if o['decision'] == 'include']
counts = dict(
    identified=1627, auto_excluded_eeg=130, titles_screened=1497, excluded_title=1309, abstracts_screened=188,
    excluded_abstract=188 - len(rows), reports_sought=len(rows),
    not_retrieved=sum(o['decision'] == 'not retrieved' for o in out),
    assessed=sum(o['decision'] != 'not retrieved' for o in out),
    excluded_fulltext=sum(o['decision'].startswith('exclude') for o in out),
    merged=sum(o['decision'].startswith('merge') for o in out),
    studies_included=len(inc),
    probe_yes=sum(o['probe'] == 'YES' for o in inc), probe_no=sum(o['probe'] == 'NO' for o in inc),
    unclassifiable=sum(o['probe'] == 'UNCLASSIFIABLE' for o in inc),
    privacy=sum(o['motivation'] == 'privacy' for o in inc),
    privacy_probe=sum(o['motivation'] == 'privacy' and o['probe'] == 'YES' for o in inc),
    generalisation=sum(o['motivation'] == 'generalisation' for o in inc),
    generalisation_probe=sum(o['motivation'] == 'generalisation' and o['probe'] == 'YES' for o in inc),
    audit_recall='8 of the 9 papers included in the original audit were retrieved (Iwasawa et al. 2020 was not)')
json.dump(counts, open(os.path.join(HERE, 'prisma_counts.json'), 'w'), indent=1)
print(json.dumps(counts, indent=1))

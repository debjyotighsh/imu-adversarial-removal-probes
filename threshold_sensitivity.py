"""Sensitivity of the checklist's conclusions to the 'recoverable' line (10 % in protocol_rule.py, a convention).

Re-reads the stored results of the 16 development and validation pairs and the two USC-HAD conditions and, for each
threshold T, counts: pairs whose selected best-of-three reduction P is under T ('recoverable'); pairs where the linear-only
report (B1) or the best-of-three naive best case (B2) falls on the other side of T than P; and pairs flagged 'no benefit'
(best-of-three reduction on half A under T at every lambda). No new runs.
    python threshold_sensitivity.py
"""
import numpy as np

import protocol_rule as R
import protocol_validation_report as V

USC = [('U1 USC-HAD ambulatory', 'validate_uschad_amb', 'activity', 'probe_activity', 'disc_act_acc', 1 / 3, None),
       ('U2 USC-HAD all twelve', 'validate_uschad_all', 'activity', 'probe_activity', 'disc_act_acc', 1 / 11, None)]
GROUPS = (('development (10)', V.DEV), ('HHAR validation (6)', V.NEW), ('USC-HAD (2)', USC))
THR = (5, 10, 15, 20, 25, 50)

base = {}
for g, conds in GROUPS:
    base[g] = [x for x in (V.analyse(c) for c in conds) if x]

print('Selected best-of-three reduction P (%), sorted:')
allrows = [a for g in base for a in base[g]]
for a in sorted(allrows, key=lambda a: a['prot']):
    print(f"   {a['prot']:6.1f}  B1 {a['b1']:6.1f}  B2 {a['b2']:6.1f}  {a['name']} / {a['factor']}")

print(f"\n{'T (%)':>6} {'group':<22}{'P < T':>7}{'B1 differs':>12}{'B2 differs':>12}{'no benefit':>12}")
for T in THR:
    R.RECOVERABLE_BELOW = T
    tot = np.zeros(4, int)
    for g, conds in GROUPS:
        rows = [x for x in (V.analyse(c) for c in conds) if x]
        n = np.array([sum(a['vp'] == 'recoverable' for a in rows), sum(a['v1'] != a['vp'] for a in rows),
                      sum(a['v2'] != a['vp'] for a in rows), sum(a['use']['protocol']['flag_no_benefit'] for a in rows)])
        tot += n
        print(f"{T:>6} {g:<22}" + ''.join(f'{x:>12}' if i else f'{x:>7}' for i, x in enumerate(n)))
    print(f"{T:>6} {'all 18':<22}" + ''.join(f'{x:>12}' if i else f'{x:>7}' for i, x in enumerate(tot)))
R.RECOVERABLE_BELOW = 10

"""Conservative pilot screening, not a statistical power calculation."""
def assess(report):
    groups=report.get('groups',{}); issues=[]
    if len(groups)<2: issues.append('At least two subgroups required for disparity assessment.')
    for name,g in groups.items():
        if g['n']<30 or min(g['tp']+g['fn'],g['tn']+g['fp'])<10:
            issues.append(f'{name}: require at least 30 records and 10 outcomes of each class for pilot bootstrap screening.')
    return {'eligible_for_bootstrap':not issues,'issues':issues,'policy':'Pilot heuristic only; not proof of representativeness or statistical power.'}

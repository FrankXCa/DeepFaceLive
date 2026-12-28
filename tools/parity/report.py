"""Console and JSON reports, one result per fixture and stage."""

from collections import Counter
import json


def write_report(report, out_dir):
    counts = Counter(r['status'] for r in report['results'])
    report['summary'] = {k: counts[k] for k in ('PASS', 'FAIL', 'SKIPPED', 'ERROR')}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / 'parity_report.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    for row in report['results']:
        print(row['fixture'], row['stage'], row['status'], row.get('reason', ''))
        for failure in row.get('failures', []):
            print('  ', failure)
    print(report['summary'])
    return 2 if counts['FAIL'] or counts['ERROR'] else 0

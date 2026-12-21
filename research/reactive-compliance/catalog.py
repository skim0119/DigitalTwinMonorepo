"""Index original Pi downloads locally. Does not score, replay or validate trials."""
import csv
import hashlib
import json
import re
from pathlib import Path

from link_inputs import DATA, ROOT, link

ARCHIVES = ROOT/'data/archives'


def recordings():
    yield from ARCHIVES.glob("*/marker-pilot/*.jsonl")
    yield from ARCHIVES.glob('*/files/home/*/marker-pilot/*.jsonl')
    for directory in sorted(ARCHIVES.glob('loihi-*')):
        if directory.is_dir():
            link(DATA/'experiments/RC11/archives'/directory.name, directory)
            yield from directory.glob('trial-*/*-20*.jsonl')


def describe(path):
    metadata = {}
    digest = hashlib.sha256()
    # Retain explicit event labels. Missing completion is not proof of a failed lap.
    with path.open('rb') as f:
        for line in f:
            digest.update(line)
            if not any(tag in line[:80] for tag in (
                    b'"protocol"', b'"geometry"', b'"session"', b'"motion_circuit"',
                    b'"position_source"', b'"physical_async"', b'"complete"', b'"abort"',
                    b'"preload_checked"', b'"adaptive_preflight"')):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            metadata[row.get('kind')] = row
    p = metadata.get('protocol', {})
    name = path.name
    mode = metadata.get('session', {}).get('mode', '')
    family = ('recovery' if name.startswith('preload') else
              'RC12' if name.startswith('async40') else
              'RC11' if 'motion_circuit' in metadata or '-cpg-' in name or name.startswith('adaptive-')
              else 'RC10')
    match = re.search(r'(20\d{6})T\d{6}', name)
    date = match[1] if match else 'undated'
    view = DATA/'experiments'/family/date/'raw'/path.parent.name/name
    link(view, path)
    feedback = re.search(r'-(off|on)-', name)
    backend = ('async Loihi intended' if 'physical_async' in metadata else
               'Loihi teacher' if '-teacher-' in name else
               'Loihi requested' if p.get('loihi') else
               'local' if p.get('loihi') is False else '')
    state = 'abort' if 'abort' in metadata else 'complete' if 'complete' in metadata else 'unclassified'
    return dict(study=family, date_utc=date, name=name, mode=mode,
                condition=metadata.get('physical_async',{}).get('condition',
                    metadata.get('adaptive_preflight',{}).get('condition','')),
                feedback_label=feedback[1] if feedback else '', backend_label=backend,
                period_s=p.get('period_s',''), shape=p.get('shape',''),
                radius_mm=metadata.get('geometry',{}).get('radius_mm',''),
                source=metadata.get('position_source',{}).get('topic',''),
                logged_status=state, preload_checked='preload_checked' in metadata,
                reason=metadata.get('abort',{}).get('reason',''),
                sha256=digest.hexdigest(), original=str(path.relative_to(ROOT)),
                local_view=str(view.relative_to(DATA)),
                metadata=json.dumps(metadata, separators=(',',':')))


if __name__ == '__main__':
    files = sorted(set(recordings()))
    if not files:
        raise SystemExit('No local archives found. Existing manifest preserved.')
    rows = [describe(p) for p in files]
    target = DATA/'manifest.csv'
    with target.with_suffix('.tmp').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    target.with_suffix('.tmp').replace(target)
    print(f'Indexed {len(rows)} local recording paths')

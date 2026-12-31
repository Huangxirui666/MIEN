"""Bind the archived event manifests to a local copy of the processed structures."""
import argparse
import csv
from pathlib import Path

MANIFESTS = Path(__file__).resolve().parents[1] / 'data/model_manifests'


def read(name):
    with (MANIFESTS / name).open(encoding='utf-8', newline='') as stream:
        return {row['event_id']: row for row in csv.DictReader(stream)}


def bind(events, root, output):
    for event in events:
        for key, value in event.items():
            if key.endswith('_path') and value:
                path = root / value
                if not path.is_file():
                    raise FileNotFoundError(f'Missing {path}. Check extracted assets and --inputs.')
                event[key] = str(path)
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(events[0]))
        writer.writeheader()
        writer.writerows(events)
    print(f'{len(events)} events: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path('work/inputs'))
    parser.add_argument('--out-dir', type=Path, default=Path('work/prepared'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--test-only', action='store_true', help='Prepare test inputs only (default)')
    mode.add_argument('--all-events', action='store_true', help='Require a separate local library of all screened structures')
    args = parser.parse_args()
    root = args.inputs.resolve()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    events = read('prepared_events.csv')
    splits = read('splits.csv')
    screened = read('screened.csv')
    audit = read('screening.csv')
    with (MANIFESTS / 'pocket_duplicates.csv').open() as stream:
        duplicates = {r['duplicate_event_id']: r['kept_event_id'] for r in csv.DictReader(stream)}
    if (len(audit) != 13106 or len(screened) != 10720 or len(events) != 7801
            or {k for k, r in audit.items() if r['reason'] == 'ok'} != screened.keys()
            or screened.keys() - duplicates.keys() != events.keys()
            or events.keys() != splits.keys() or not set(duplicates.values()) <= events.keys()):
        raise ValueError('Screening, duplicate and split manifests disagree')
    for eid, event in events.items():
        for k in ('entry_id', 'homology_cluster', 'split'):
            if event[k] != splits[eid][k]:
                raise ValueError(f'{eid}: incorrect {k}')
    if not args.all_events:
        bind([r for r in events.values() if r['split'] == 'test'], root, args.out_dir / 'test_events.csv')
    else:
        bind(list(screened.values()), root, args.out_dir / 'screened.csv')
        bind(list(events.values()), root, args.out_dir / 'prepared_events.csv')


if __name__ == '__main__':
    main()

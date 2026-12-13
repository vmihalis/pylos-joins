"""Run the final six-source configuration without requiring a historical database."""
import argparse
import json
import sqlite3
from pathlib import Path

import resume_display as scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdfs', type=Path)
    parser.add_argument('live', type=Path, help='local photo tree, with a writable revision directory')
    parser.add_argument('--jobs', type=int, default=3, choices=range(1, 17))
    args = parser.parse_args()
    old = args.live / 'display' / 'display.db'
    if old.exists():
        raise SystemExit('Use a separate photo tree without a previous-generation display database.')
    # Make a new DB using the original schema. Seed only the software version.
    # When resuming, the original implementation checks this digest before using any rows.
    folder = args.live / 'revision'
    folder.mkdir(exist_ok=True)
    path = folder / 'revision.db'
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS version(value TEXT PRIMARY KEY)')
            if not db.execute('SELECT 1 FROM version').fetchone():
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='scores'").fetchone():
                    raise ValueError('refusing to relabel a database')
                db.execute('INSERT INTO version VALUES (?)', (scan.version(),))
    finally:
        db.close()
    scan.run(args.pdfs, args.live, args.jobs)
    db = sqlite3.connect(path)
    try:
        expected = json.loads((scan.HERE / 'recovery/revision.json').read_text())
        for table in ('version', 'done', 'scores'):
            actual = sorted(map(list, db.execute('SELECT * FROM ' + table)))
            if actual != sorted(expected[table]):
                raise SystemExit(f'{table} differs or run incomplete. See {folder / "summary.json"}')
    finally:
        db.close()
    print('Full score export agrees.')


if __name__ == '__main__':
    main()

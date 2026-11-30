"""Candidate runtime identities and strict pin checks."""
import argparse
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
RECORDS = 'harness/start/runtime_builds.json'


def record(build, root=ROOT):
    data = json.loads((Path(root) / RECORDS).read_text())
    if build not in data:
        raise ValueError('unregistered candidate build: ' + build)
    value = data[build]
    if not re.fullmatch('[0-9a-f]{16}', value['srt']) or not re.fullmatch('[0-9a-f]{64}', value['patch_sha256']):
        raise ValueError('malformed runtime identity')
    return value


def pin_path(build, root=ROOT):
    record(build, root)
    return Path(os.environ['MENDSET_BUILDS']) / build


def readonly(path, expected):
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o222 or path.read_text() != expected + '\n':
        raise ValueError('missing, mutable or stale identity record: ' + str(path))


def verify(build, pin, root=ROOT, archive=None):
    value = record(build, root)
    if archive is not None:
        target = Path(archive)
        (target / 'runtime_build.json').write_text(json.dumps(dict(build=build, **value), sort_keys=True) + '\n')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('pin', 'verify'))
    parser.add_argument('build')
    parser.add_argument('--pin', type=Path)
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args()
    if args.action == 'pin':
        print(pin_path(args.build) / 'python')
    else:
        verify(args.build, args.pin or pin_path(args.build), archive=args.archive)


if __name__ == '__main__':
    main()

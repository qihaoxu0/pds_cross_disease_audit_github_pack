"""Read-only verification of the complete frozen primary-branch inventory."""
import hashlib
import json
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
HERE = Path(__file__).resolve().parent
MANIFEST = HERE / 'FROZEN_ARTIFACT_MANIFEST.json'


def main():
    frozen = json.loads(MANIFEST.read_text())
    expected = frozen['files']
    actual = {str(p.relative_to(HERE)) for p in HERE.rglob('*') if p.is_file() and p != MANIFEST}
    errors = []
    if actual != set(expected):
        errors.append({'missing': sorted(set(expected) - actual), 'extra': sorted(actual - set(expected))})
    for name, entry in expected.items():
        path = HERE / name
        if path.is_file():
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha != entry['sha256'] or path.stat().st_size != entry['bytes']:
                errors.append({'file': name, 'expected': entry['sha256'], 'actual': sha})
    result = {'status': 'PASS' if not errors else 'FAIL', 'files': len(expected),
              'manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), 'errors': errors}
    print(json.dumps(result, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

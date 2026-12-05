"""Restore permission-controlled local files from an authorized original or full release ZIP."""
import argparse, hashlib, json, zipfile
from pathlib import Path, PurePosixPath
ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    manifest = json.loads((ROOT/'LOCAL_DATA_MANIFEST.json').read_text())
    with zipfile.ZipFile(args.archive) as z:
        # Only exact allowlisted paths, with at most a single archive-root directory.
        selected = {}
        for name, expected in manifest.items():
            matches = [n for n in z.namelist() if n == name or (len(PurePosixPath(n).parts) == len(PurePosixPath(name).parts)+1 and '/'.join(PurePosixPath(n).parts[1:]) == name)]
            if len(matches) != 1:
                raise SystemExit(f'Missing or ambiguous local file: {name}')
            data = z.read(matches[0]); digest = hashlib.sha256(data).hexdigest()
            if len(data) != expected['bytes'] or digest != expected['sha256']:
                raise SystemExit(f'Hash mismatch: {name}')
            target = ROOT/name
            if target.is_symlink() or any(p.is_symlink() for p in target.parents if p != ROOT.parent):
                raise SystemExit(f'Refusing symlink destination: {name}')
            if target.exists() and target.read_bytes() != data:
                raise SystemExit(f'Refusing to overwrite a different local file: {name}')
            selected[name] = data
        for name, data in selected.items():
            target = ROOT/name; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(data)
            print(f'Restored: {name}')
    print('Local restoration complete. These files remain git-ignored; check git status before committing.')

if __name__ == '__main__':
    main()

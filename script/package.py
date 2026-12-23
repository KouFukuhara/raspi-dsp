"""Build the portable development ZIP from the current project."""
import argparse
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROOT_FILES = (
    '.gitignore', 'README.md', 'AGENTS.md', 'REPORT.MD', 'requirements.txt',
    'runs/README.md',
)
FILE_TYPES = {
    'script': {'.py', '.sh'},
    'config': {'.json', '.service'},
    'web': {'.html', '.css', '.js'},
    'calibration': {'.txt'},
    'docs': {'.md'},
    'tests': {'.py'},
}


def package_files(root):
    files = [root / name for name in ROOT_FILES]
    for directory, suffixes in FILE_TYPES.items():
        for path in (root / directory).rglob('*'):
            relative = path.relative_to(root)
            if (path.is_file() and path.suffix in suffixes
                    and not any(part.startswith('.') or part == '__pycache__' for part in relative.parts)):
                files.append(path)
    for path in files:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f'梱包対象を確認してください: {path}')
    return sorted(set(files))


def build_archive(root, destination):
    files = package_files(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.zip', delete=False) as file:
        temporary = Path(file.name)
    try:
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=9) as archive:
            for path in files:
                archive.write(path, Path('raspi-dsp') / path.relative_to(root))
        with ZipFile(temporary) as archive:
            if archive.testzip() is not None or len(archive.namelist()) != len(files):
                raise ValueError('ZIP完全性検査に失敗')
            for path in files:
                if archive.read(str(Path('raspi-dsp') / path.relative_to(root))) != path.read_bytes():
                    raise ValueError(f'梱包中にファイルが更新されました: {path}')
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return len(files)


def main():
    parser = argparse.ArgumentParser(description='Pi移行用の開発ZIPを生成')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / 'raspi-dsp.zip')
    args = parser.parse_args()
    count = build_archive(PROJECT_ROOT, args.output.resolve())
    print(f'{args.output}: {count} files, CRC OK')


if __name__ == '__main__':
    main()

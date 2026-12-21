import ctypes
from ctypes import wintypes
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


def build_and_install():
    root = Path(__file__).resolve().parents[2]
    mod_name = 'Pikmin 2 RUS Mod'
    load = Path(os.environ['APPDATA']) / 'eden' / 'load'
    destination = load / '0100D680194B2000' / mod_name / 'romfs'
    backup = load / '.pikmin-2-rus-mod-romfs-backup'
    if backup.exists():
        raise RuntimeError(f'Previous installation backup still exists: {backup}')

    subprocess.run([sys.executable, '-B', str(root / 'build.py')], cwd=root, check=True)
    prefix = f'{mod_name}/romfs/'
    with TemporaryDirectory(prefix='.pikmin-2-rus-mod-', dir=load) as folder:
        staged = Path(folder) / mod_name / 'romfs'
        with ZipFile(root / 'release' / f'{mod_name}.zip') as archive:
            archive.extractall(folder, [name for name in archive.namelist() if name.startswith(prefix)])
        if not (staged / 'pikmin2/message/mesRes_engUS.szs').is_file():
            raise RuntimeError('Built ZIP is missing the Pikmin 2 translation')

        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination.rename(backup)
        try:
            staged.rename(destination)
        except OSError:
            if backup.exists():
                backup.rename(destination)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    print(f'Eden mod installed: {destination}')


if __name__ == '__main__':
    try:
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        mutex = kernel32.CreateMutexW(None, False, 'Local\\Pikmin2RUSModInstallEden')
        if not mutex:
            raise ctypes.WinError(ctypes.get_last_error())
        if kernel32.GetLastError() == 183:
            raise RuntimeError('Eden mod installation is already running')
        try:
            build_and_install()
        finally:
            kernel32.CloseHandle(mutex)
    except (OSError, RuntimeError, subprocess.CalledProcessError, BadZipFile, ValueError) as error:
        sys.exit(f'post-commit: Eden mod update failed: {error}')



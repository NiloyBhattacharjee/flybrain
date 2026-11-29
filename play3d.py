"""Play the 3D fly game: starts the brain server, then the Godot game.  python play3d.py

Extra arguments after `--` go to the game (e.g. `python play3d.py -- test` for the screenshot test).
"""
import glob
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def godot():
    found = glob.glob(os.path.expandvars(r'%LOCALAPPDATA%\Microsoft\WinGet\Packages\GodotEngine.GodotEngine*\Godot_v4*_win64.exe'))
    found = [f for f in found if not f.endswith('_console.exe')] or found
    if not found:
        sys.exit('Godot not found. Install it with:  winget install GodotEngine.GodotEngine')
    return found[0]


def main():
    server = subprocess.Popen([sys.executable, str(HERE / 'server.py')], stdout=subprocess.PIPE, text=True, cwd=HERE)
    for line in server.stdout:                                  # wait until the brain is awake
        print(line, end='', flush=True)
        if line.startswith('READY'):
            break
    extra = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    try:
        subprocess.run([godot(), '--path', str(HERE / 'godot')] + (['--'] + extra if extra else []))
    finally:
        server.terminate()


if __name__ == '__main__':
    main()

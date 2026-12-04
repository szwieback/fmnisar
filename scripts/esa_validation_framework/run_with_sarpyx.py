"""Run a script against a chosen sarpyx checkout, bypassing the env's editable install.

The sarpyx env has sarpyx installed editable from ~/Documents/sarpyx (now on v2.0.1). Its import hook sits on
sys.meta_path ahead of PYTHONPATH, so this launcher drops that hook and puts the given checkout first on sys.path.
Old code (main, 2aadee3) lives in the git worktree ~/Documents/sarpyx-main.

    ~/miniforge3/envs/sarpyx/bin/python scripts/esa_validation_framework/run_with_sarpyx.py ~/Documents/sarpyx-main <script.py> [args...]
"""
import runpy
import sys
from pathlib import Path

checkout = str(Path(sys.argv[1]).expanduser().resolve())
script = sys.argv[2]
# drop the editable-install finder so the checkout below is what gets imported
sys.meta_path = [f for f in sys.meta_path if 'editable' not in getattr(f, '__name__', type(f).__name__).lower()
                 and 'editable' not in getattr(f, '__module__', '').lower()]
sys.path.insert(0, checkout)
import sarpyx  # noqa: E402
assert Path(sarpyx.__file__).resolve().is_relative_to(checkout), sarpyx.__file__
print(f'sarpyx from {Path(sarpyx.__file__).parent}', flush=True)
sys.argv = sys.argv[2:]
runpy.run_path(script, run_name='__main__')

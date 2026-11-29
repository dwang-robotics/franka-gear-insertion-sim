"""Rebuild every graph with the titles in graph_titles.ini, then refresh the copies in gear_results/new_graphs.

Run from C:\\IsaacLab:  uv run python gear_results/update_graphs.py
Reads the saved run data only (no simulation); takes about a minute. Other files in new_graphs are left alone.
"""
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from graph_titles import IN_NEW  # noqa: E402

for script in ("make_graphs.py", "make_finger_graphs.py"):
    print("running", script)
    subprocess.run([sys.executable, os.path.join(HERE, script)], check=True, stdout=subprocess.DEVNULL)

src, dst = os.path.join(HERE, "finger_soft", "graphs"), os.path.join(HERE, "new_graphs")
os.makedirs(dst, exist_ok=True)
for a, b in IN_NEW.items():
    for attempt in range(10):  # an image viewer holding the file open can block the write for a moment
        try:
            shutil.copyfile(os.path.join(src, a), os.path.join(dst, b))
            print("new_graphs:", b)
            break
        except OSError:
            time.sleep(0.5)
    else:
        print(f"new_graphs: COULD NOT WRITE {b} (close it in any image viewer and run again)")
print("done; titles are in", os.path.join(HERE, "graph_titles.ini"))

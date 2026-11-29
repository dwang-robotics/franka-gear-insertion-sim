"""Graph titles and subtitles come from gear_results/graph_titles.ini, so they can be edited without touching code.

Each graph has a section named after its file, e.g.

    [3_sink_peak.png]
    title = Softer fingers sink deeper into the gear
    subtitle = Depth when the fingers close

Edit the text, save, then rebuild:  uv run python gear_results/update_graphs.py
A graph that is not in the file yet is added with its built-in title the first time it is drawn.
Write \\n inside a title or subtitle to break the line.
"""
import configparser
import os

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph_titles.ini")
HEADER = """\
; Graph titles and subtitles. Edit the text after "title =" and "subtitle =", save, then run from C:\\IsaacLab:
;     uv run python gear_results/update_graphs.py
; Each [section] is the graph's file name. Write \\n to break a line. Delete a section to get the built-in text back.
; (in = also copied into gear_results/new_graphs under the name shown)

"""
IN_NEW = {  # source graph -> its name in gear_results/new_graphs
    "0_what_happened.png": "1.png",
    "3_sink_peak.png": "2.png",
    "6_peak_along_shaft.png": "3.png",
    "7_peak_sideways.png": "4.png",
    "16_peak_vertical.png": "5.png",
}


def _read():
    cp = configparser.ConfigParser(interpolation=None)
    cp.optionxform = str
    if os.path.exists(FILE):
        cp.read(FILE, encoding="utf-8")
    return cp


def _write(cp):
    with open(FILE, "w", encoding="utf-8") as f:
        f.write(HEADER)
        for s in cp.sections():
            if s in IN_NEW:
                f.write(f"; in new_graphs as {IN_NEW[s]}\n")
            f.write(f"[{s}]\n")
            for k, v in cp[s].items():
                f.write(f"{k} = {v}\n")
            f.write("\n")


def apply(name, main, sub):
    """Title and subtitle for graph file `name`: the edited text from the .ini if present, else the given text,
    which is then added to the .ini so it can be edited next time."""
    cp = _read()
    if not cp.has_section(name):
        cp.add_section(name)
        cp[name]["title"] = main.replace("\n", "\\n")
        cp[name]["subtitle"] = sub.rstrip("\n").replace("\n", "\\n")
        _write(cp)
    sec = cp[name]
    return sec.get("title", main).replace("\\n", "\n"), sec.get("subtitle", sub).replace("\\n", "\n")

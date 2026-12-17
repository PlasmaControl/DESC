"""Fill the page template with the generated tables and the text sections."""
import subprocess

BC = "/home/claude/desc/bspline_comparison"
tables = subprocess.run(["python3", "make_page_tables.py"], cwd=BC, capture_output=True, text=True).stdout
parts = {}
cur = None
for line in tables.splitlines():
    if line.startswith("<!-- "):
        cur = line[5:-4].strip()
        parts[cur] = []
    elif cur:
        parts[cur].append(line)
T = {k: "\n".join(v) for k, v in parts.items()}

S = {}
exec(open("/home/claude/work/page/text.py").read(), {"T": T, "S": S})

html = open("/home/claude/work/page/index.html").read()
for k, v in S.items():
    html = html.replace(f"@@{k}@@", v)
assert "@@" not in html, [l for l in html.splitlines() if "@@" in l]
open("/home/claude/work/page/out/index.html", "w").write(html)
print("ok", len(html))

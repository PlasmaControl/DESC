"""HTML tables for the high-L comparison page, from the result files in this folder.

Usage: python make_page_tables.py > tables.html
Reads experiments_<device>.json, heliotron_runs.json and surface_distance_results.txt.
"""
import json, re

surf = {}
for line in open("surface_distance_results.txt"):
    m = re.match(r"eq_(\S+?)_(\S+)\.h5\s+max ([0-9.e+-]+) m", line)
    if m:
        surf[(m.group(1), m.group(2))] = float(m.group(3))
REF_F = {"NCSX": 1.7297e-3, "ARIES-CS": 4.4130e-4, "HELIOTRON": 3.0214e-4}
REF_MODES = {"NCSX": 1443, "ARIES-CS": 1443, "HELIOTRON": 598}


def e(x):
    a, b = ("%.1e" % x).split("e")
    return f"{a}&times;10<sup>{int(b)}</sup>"


def mm(x):
    return "%.1f mm" % (1e3 * x) if x < 0.00995 else "%.1f cm" % (1e2 * x)


def name(r):
    if r["basis"] == "zernike":
        return f'<span class="z">Zernike L={r["L"]}</span>'
    return (f'<span class="s">Spline degree {r["degree"]}, {r["L"]} intervals</span>'
            f'<br><span class="note">cut {r["cut"]}, {r["nq"]} Gauss pts per interval</span>')


def device_table(dev, labels, extra=None):
    rows = {r["label"]: r for r in json.load(open(f"experiments_{dev}.json"))}
    out = ['<div class="tablewrap"><table><thead><tr><th>Run</th><th class="num">Force error</th>'
           '<th class="num">vs stored</th><th class="num">Surface distance</th><th class="num">iota diff</th>'
           '<th class="num">Modes</th><th class="num">Nodes</th><th class="num">Iterations</th>'
           '<th class="num">s / iteration</th><th class="num">Total</th></tr></thead><tbody>',
           f'<tr class="ref"><td>Stored L=24 solution</td><td class="num">{e(REF_F[dev])}</td><td class="num">1</td>'
           f'<td class="num">&ndash;</td><td class="num">&ndash;</td><td class="num">{REF_MODES[dev]}</td>'
           '<td class="num"></td><td class="num"></td><td class="num"></td><td class="num"></td></tr>']
    for lab in labels:
        if lab not in rows:
            continue
        r = rows[lab]
        t, it = r["solve_time_s"], r["iterations"]
        sd = surf.get((dev, lab))
        out.append(
            f'<tr><td>{name(r)}</td><td class="num">{e(r["F_norm"])}</td>'
            f'<td class="num">{r["F_norm"] / REF_F[dev]:.2f}</td>'
            f'<td class="num">{mm(sd) if sd else "&ndash;"}</td>'
            f'<td class="num">{100 * r["dprofile_max_rel"]:.2f}%</td><td class="num">{r["modes"]}</td>'
            f'<td class="num">{r["grid_nodes"]}</td><td class="num">{it}</td><td class="num">{t / it:.0f}</td>'
            f'<td class="num">{t / 60:.0f} min</td></tr>')
    out.append("</tbody></table></div>")
    return "\n".join(out)


def heliotron_table():
    runs = {r["label"]: r for r in json.load(open("heliotron_runs.json"))}
    diag = {r["label"]: r for r in json.load(open("experiments_HELIOTRON.json"))}
    out = ['<div class="tablewrap"><table><thead><tr><th>Basis</th><th>Path</th><th class="num">Force error</th>'
           '<th class="num">vs stored</th><th class="num">Surface distance</th><th class="num">Axis shift</th>'
           '<th class="num">Current diff</th><th class="num">Modes</th><th class="num">Solves</th>'
           '<th class="num">Iterations</th><th class="num">Total</th></tr></thead><tbody>',
           f'<tr class="ref"><td>Stored L=24</td><td></td><td class="num">{e(REF_F["HELIOTRON"])}</td><td class="num">1</td>'
           '<td class="num">&ndash;</td><td class="num">&ndash;</td><td class="num">&ndash;</td>'
           f'<td class="num">598</td><td></td><td></td><td></td></tr>']
    for lab, b, path in [("z_direct", "z", "outright"), ("z_cont", "z", "continuation"),
                         ("s_direct", "s", "outright"), ("s_cont", "s", "continuation")]:
        if lab not in runs:
            continue
        r, d = runs[lab], diag.get(lab, {})
        bn = ('<span class="z">Zernike L=24</span>' if b == "z"
              else '<span class="s">Spline degree 3, 16 intervals</span>')
        sd = surf.get(("HELIOTRON", lab))
        out.append(
            f'<tr><td>{bn}</td><td>{path}</td><td class="num">{e(r["F_norm"])}</td>'
            f'<td class="num">{r["F_norm"] / REF_F["HELIOTRON"]:.2f}</td>'
            f'<td class="num">{mm(sd) if sd else "&ndash;"}</td>'
            f'<td class="num">{mm(abs(d["daxis_R"])) if "daxis_R" in d else "&ndash;"}</td>'
            f'<td class="num">{100 * d["dprofile_max_rel"]:.2f}%</td>' if "dprofile_max_rel" in d else
            f'<tr><td>{bn}</td><td>{path}</td><td class="num">{e(r["F_norm"])}</td><td></td><td></td><td></td><td></td>')
        out[-1] += (f'<td class="num">{r["modes"]}</td><td class="num">{r["solves"]}</td>'
                    f'<td class="num">{r["iterations"]}</td><td class="num">{r["total_time_s"] / 60:.0f} min</td></tr>')
    out.append("</tbody></table></div>")
    return "\n".join(out)


if __name__ == "__main__":
    print("<!-- NCSX -->")
    print(device_table("NCSX", ["zern_L24", "zern_L16", "p3_L16_cut0.5_nq3", "p5_L12_cut0.5_nq4",
                                "p3_L16_cut1", "p5_L12_cut0.5"]))
    print("<!-- ARIES -->")
    print(device_table("ARIES-CS", ["zern_L24", "p3_L16_cut0.5_nq3"]))
    print("<!-- HELIOTRON -->")
    print(heliotron_table())

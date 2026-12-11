"""Gate verifier for GATES.md. Usage: python scripts/verify.py <G1..G9>
Prints '<Gn> PASS' and exits 0 when the gate's outcome is observed; otherwise
prints '<Gn> FAIL: <reason>' and exits 1. Every check measures the artifact.
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def p(*parts):
    return os.path.join(ROOT, *parts)


def fail(g, msg):
    print(f"{g} FAIL: {msg}")
    sys.exit(1)


def g1():
    code = (
        "import numpy, scipy, torch, sklearn, matplotlib, seaborn, pandas, httpx;"
        "import torch as t;"
        "print('torch', t.__version__, 'cuda', t.cuda.is_available())"
    )
    r = subprocess.run([p(".venv", "Scripts", "python.exe"), "-c", code],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        fail("G1", f"import failed: {r.stderr.strip()[-400:]}")
    print("G1 PASS:", r.stdout.strip())


def g2():
    for tool, token in (("pdflatex", "pdfTeX"), ("bibtex", "BibTeX")):
        r = subprocess.run([tool, "--version"], capture_output=True, text=True, timeout=60)
        if r.returncode != 0 or token.lower() not in (r.stdout + r.stderr).lower():
            fail("G2", f"{tool} not runnable or unexpected output")
    print("G2 PASS: pdflatex + bibtex runnable")


def g3():
    f = p("data", "lacuna", "proposals_and_sources.json")
    if not os.path.exists(f):
        fail("G3", "data/lacuna/proposals_and_sources.json missing")
    d = json.load(open(f, encoding="utf-8"))
    hyps = d.get("hypotheses_inspected", [])
    if len(hyps) < 5:
        fail("G3", f"only {len(hyps)} hypotheses inspected, need >=5")
    for h in hyps:
        if not h.get("id") or not h.get("full_view_obtained"):
            fail("G3", f"hypothesis {h.get('id')} lacks id or full view flag")
    papers = d.get("papers_verified", [])
    if len(papers) < 3:
        fail("G3", f"only {len(papers)} papers verified, need >=3")
    for pa in papers:
        ident = pa.get("arxiv_id") or pa.get("doi") or pa.get("url")
        if not ident or not pa.get("title"):
            fail("G3", f"paper entry lacks identifier/title: {pa}")
    res = d.get("resources_verified", [])
    if len(res) < 2:
        fail("G3", f"only {len(res)} resources verified, need >=2")
    for r in res:
        if not r.get("url"):
            fail("G3", f"resource lacks url: {r}")
    print(f"G3 PASS: {len(hyps)} hypotheses, {len(papers)} papers, {len(res)} resources")


def g4():
    f = p("results", "experimental_protocol.md")
    if not os.path.exists(f):
        fail("G4", "results/experimental_protocol.md missing")
    text = open(f, encoding="utf-8").read()
    for sec in ("## Hypothesis", "## Formal", "## Baselines", "## Ablations", "## Citations"):
        if sec.lower() not in text.lower():
            fail("G4", f"missing section '{sec}'")
    if len(text) < 1500:
        fail("G4", f"protocol suspiciously short ({len(text)} chars)")
    print(f"G4 PASS: protocol {len(text)} chars, all sections present")


def g5():
    f = p("results", "metrics.json")
    if not os.path.exists(f):
        fail("G5", "results/metrics.json missing")
    d = json.load(open(f, encoding="utf-8"))
    runs = d.get("runs", d if isinstance(d, list) else None)
    if runs is None:
        fail("G5", "no 'runs' key and not a list")
    conds = {}
    for r in runs:
        c = r.get("condition")
        s = r.get("seed")
        if c is None or s is None:
            fail("G5", f"run missing condition/seed: {r}")
        conds.setdefault(c, set()).add(s)
        for k in ("final_acc", "final_loss"):
            v = r.get(k)
            if not isinstance(v, (int, float)) or v != v:
                fail("G5", f"run {c}/seed{s}: {k} not finite: {v}")
        lat = r.get("latency_s")
        if not isinstance(lat, (int, float)) or lat <= 0:
            fail("G5", f"run {c}/seed{s}: bad latency_s {lat}")
        if r.get("peak_mem_mb") is None:
            fail("G5", f"run {c}/seed{s}: peak_mem_mb missing")
        traj = r.get("trajectory")
        if not isinstance(traj, list) or not traj:
            fail("G5", f"run {c}/seed{s}: empty trajectory")
    if len(conds) < 3:
        fail("G5", f"only {len(conds)} conditions, need >=3")
    for c, seeds in conds.items():
        if len(seeds) < 3:
            fail("G5", f"condition {c} has {len(seeds)} seeds, need >=3")
    flat = json.dumps(d)
    if "NaN" in flat or "Infinity" in flat:
        fail("G5", "NaN/Infinity literal found in metrics.json")
    print(f"G5 PASS: {len(conds)} conditions x {min(len(s) for s in conds.values())}+ seeds, {len(runs)} runs")


def g6():
    figs = ["fig1_architecture", "fig2_training_dynamics", "fig3_ablation_tradeoffs", "fig4_error_and_distribution"]
    for name in figs:
        for ext in ("pdf", "png"):
            f = p("paper", "figures", f"{name}.{ext}")
            if not os.path.exists(f):
                fail("G6", f"missing {name}.{ext}")
            if os.path.getsize(f) < 10 * 1024:
                fail("G6", f"{name}.{ext} only {os.path.getsize(f)} bytes (<10KB)")
    audit = p("results", "layout_audit.json")
    if not os.path.exists(audit):
        fail("G6", "results/layout_audit.json missing")
    a = json.load(open(audit, encoding="utf-8"))
    if a.get("overlapping_labels", -1) != 0:
        fail("G6", f"overlapping labels: {a.get('overlapping_labels')}")
    if a.get("clipped_axes", -1) != 0:
        fail("G6", f"clipped axes: {a.get('clipped_axes')}")
    sizes = {f"{n}.{e}": os.path.getsize(p("paper", "figures", f"{n}.{e}")) for n in figs for e in ("pdf", "png")}
    print(f"G6 PASS: 8 figure files >=10KB, audit clean, sizes={sizes}")


def g7():
    pdf = p("paper", "main.pdf")
    log = p("paper", "main.log")
    tex = p("paper", "main.tex")
    for f in (pdf, log, tex):
        if not os.path.exists(f):
            fail("G7", f"{os.path.relpath(f, ROOT)} missing")
    if os.path.getsize(pdf) < 40 * 1024:
        fail("G7", f"main.pdf only {os.path.getsize(pdf)} bytes")
    text = open(log, encoding="utf-8", errors="replace").read()
    errs = [ln for ln in text.splitlines() if ln.startswith("!")]
    if errs:
        fail("G7", f"{len(errs)} LaTeX errors: {errs[:3]}")
    for pat, label in ((r"Undefined citation", "undefined citations"),
                       (r"LaTeX Warning: Reference .* undefined", "undefined references"),
                       (r"Overfull \\hbox", "overfull hboxes"),
                       (r"No file .*\.pdf", "missing figure files"),
                       (r"Citation .* undefined", "undefined citations (alt)")):
        hits = re.findall(pat, text)
        if hits:
            fail("G7", f"{len(hits)} {label}: {hits[:3]}")
    t = open(tex, encoding="utf-8").read()
    for name in ("fig1_architecture", "fig2_training_dynamics", "fig3_ablation_tradeoffs", "fig4_error_and_distribution"):
        if f"figures/{name}" not in t:
            fail("G7", f"figure {name} not included in main.tex")
    pages = re.findall(r"Output written on .*?(\d+) pages", text)
    print(f"G7 PASS: main.pdf {os.path.getsize(pdf)//1024}KB, log clean, {pages}")


def g8():
    checks = []
    readme = p("README.md")
    if not os.path.exists(readme):
        fail("G8", "README.md missing")
    rt = open(readme, encoding="utf-8").read()
    for name in ("fig1_architecture", "fig2_training_dynamics", "fig3_ablation_tradeoffs", "fig4_error_and_distribution"):
        if f"figures/{name}.png" not in rt:
            fail("G8", f"README missing figure link {name}.png")
    req = p("requirements.txt")
    if not os.path.exists(req) or os.path.getsize(req) < 20:
        fail("G8", "requirements.txt missing/empty")
    cff = p("CITATION.cff")
    if not os.path.exists(cff):
        fail("G8", "CITATION.cff missing")
    ct = open(cff, encoding="utf-8").read()
    for key in ("title:", "authors:", "date-released:"):
        if key not in ct:
            fail("G8", f"CITATION.cff missing '{key}'")
    try:
        import yaml  # bundled with many installs; fallback below
        yaml.safe_load(ct)
    except ImportError:
        pass  # structural key check above stands
    rep = p("reproduce.sh")
    if not os.path.exists(rep) or os.path.getsize(rep) < 50:
        fail("G8", "reproduce.sh missing/empty")
    r = subprocess.run(["git", "rev-parse", "--git-dir"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        fail("G8", "not a git repo")
    r = subprocess.run(["git", "rev-list", "--count", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0 or int(r.stdout.strip() or 0) < 1:
        fail("G8", "no commits yet")
    r = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    if r.stdout.strip():
        fail("G8", f"dirty working tree: {r.stdout.strip()[:200]}")
    checks.append("all present")
    print(f"G8 PASS: {'; '.join(checks)}")


def g9():
    tex = open(p("paper", "main.tex"), encoding="utf-8").read()
    tells = ["lacuna", "alien-space", "alien space", "autonomously",
             "discovery exercise", "automated gate", "eight automated",
             "ai assistance", "language model"]
    hits = sorted({t for t in tells if t in tex.lower()})
    if hits:
        fail("G9", f"AI-process tells in main.tex: {hits}")
    gen = os.path.getmtime(p("scripts", "generate_figures.py"))
    fdir = p("paper", "figures")
    stale = sorted(f for f in os.listdir(fdir)
                   if os.path.getmtime(os.path.join(fdir, f)) < gen)
    if stale:
        fail("G9", f"figure files older than scripts/generate_figures.py: {stale}")
    print("G9 PASS: no process tells in main.tex, all figures newer than generator")
GATES = {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5, "G6": g6, "G7": g7, "G8": g8, "G9": g9}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in GATES:
        print(f"usage: verify.py <{'|'.join(GATES)}>")
        sys.exit(2)
    GATES[sys.argv[1]]()

"""LaTeX version of the report: documents/latex/report.tex (compiled to documents/2026-12-25_report_wl_management_latex.pdf).

The content is the one of src/report_pdf.py (same text, tables, equations, figures, same numbers read from data/Level2). This script runs the body of
report_pdf.py with LaTeX instead of reportlab: P, bullets, desc, table, fig, eq and the section styles are replaced by functions that write LaTeX.
Equations are real LaTeX (the strings given to eq()); figures are included by reference (../../figures); cross-references to figures are \\ref labels.
Run from the project root: python src/report_tex.py   (then: cd documents/latex && latexmk -pdf -outdir=build report.tex)
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "src/report_pdf.py").read_text()
head = SRC[:SRC.index("_seen = []")]
body = SRC[SRC.index("EV = json.load("):SRC.index("doc = SimpleDocTemplate(")]

SYM = re.compile(r"\b(e_0|t_0|Q_in|Q_out|Q_nat|Q_i|Q_347|Q_A|Q_B|V_y|A_c|T_s|T_m|T_b|p_c|d_s|d_a|d_i|k_0|k_1|k_2|k_r|f_r|s_1|s_2|q_0|q_1|q_2|q_p|theta_min|theta_max)\b")
ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
TAG = re.compile(r"(</?(?:b|i|super|sub|font)[^>]*>|<br/>)")


def tx(t):
    """reportlab mini-HTML -> LaTeX."""
    t = str(t)
    t = re.sub(r"Figure @@REF:(\w+)@@", lambda m: "@@R:" + m.group(1) + "@@", t)
    out = []
    for p in TAG.split(t):
        if TAG.fullmatch(p):
            if p == "<br/>": out.append(r"\\ ")
            elif p.startswith("</"): out.append("}")
            elif p.startswith("<b"): out.append(r"\textbf{")
            elif p.startswith("<i"): out.append(r"\textit{")
            elif p.startswith("<super"): out.append(r"\textsuperscript{")
            elif p.startswith("<sub"): out.append(r"\textsubscript{")
            elif p.startswith("<font"): out.append(r"\texttt{")
            continue
        maths = []
        def keep(m):
            a, b = m.group(1).split("_", 1); maths.append("$" + (r"\theta" if a == "theta" else a) + "_{" + b + "}$"); return f"\x00{len(maths) - 1}\x00"
        p = SYM.sub(keep, p)
        p = p.replace("@@R:", "\x01R").replace("@@", "\x01")
        p = "".join(ESC.get(c, c) for c in p)
        p = re.sub(r"(\d) \\%", r"\1\\,\\%", p)
        p = p.replace("->", r"$\rightarrow$").replace(">=", r"$\geq$").replace("<=", r"$\leq$")
        p = re.sub(r'"([^"]+)"', r"``\1''", p)
        p = re.sub(r"\x01R([\w\\]+)\x01", lambda m: "Figure~\\ref{fig:" + m.group(1).replace("\\_", "_") + "}", p)
        p = re.sub(r"\x00(\d+)\x00", lambda m: maths[int(m.group(1))], p)
        out.append(p)
    return "".join(out)


class _Break: pass
class _Space:
    def __init__(self, w, h): self.h = h
class _Para:
    def __init__(self, t, s): self.t, self.s = t, s
PageBreak = _Break; Spacer = _Space; Paragraph = _Para        # noqa: E305  (names used by the body of report_pdf.py)


def kind(s):
    while s is not None and s.name not in ("H1", "H2", "H3", "CAP", "SM", "NOTE", "T", "T2", "AIM", "B", "CELL", "CELLB", "BUL"):
        s = s.parent
    return s.name


TEX = []


def emit(x): TEX.append(x)


def P(t, s=None):  # noqa: N802
    s = s or ns["B"]; k = kind(s); t2 = tx(t)
    if k == "H1": emit("\n\\clearpage\n\\section*{" + t2 + "}\n" if False else "\n\\section*{" + t2 + "}\n")
    elif k == "H2": emit("\n\\subsection*{" + t2 + "}\n")
    elif k == "H3": emit("\n\\subsubsection*{" + t2 + "}\n")
    elif k == "CAP": emit("\n{\\footnotesize\\color{gray} " + t2 + "}\n")
    elif k == "SM": emit("\n{\\small " + t2 + "}\n")
    elif k == "NOTE": emit("\n\\begin{tcolorbox}[colback=orange!8,colframe=orange!70!black,boxrule=0.6pt,arc=1pt,left=6pt,right=6pt,top=4pt,bottom=4pt]\n" + t2 + "\n\\end{tcolorbox}\n")
    elif k == "T": emit("\n{\\fontsize{25}{30}\\selectfont\\bfseries " + t2 + "\\par}\n\\vspace{4pt}\n")
    elif k == "T2": emit("\n{\\large\\color{gray} " + t2 + "\\par}\n")
    elif k == "AIM": emit("\n{\\fontsize{10.5}{14}\\selectfont " + t2 + "\\par}\n")
    else: emit("\n" + t2 + "\n")


def bullets(items):
    emit("\\begin{itemize}[nosep,leftmargin=1.4em]\n" + "".join("\\item " + tx(t) + "\n" for t in items) + "\\end{itemize}\n")


def desc(items):
    emit("\\begin{itemize}[nosep,leftmargin=1.4em]\n" + "".join("\\item \\textbf{" + tx(lab) + ".} " + tx(t) + "\n" for lab, t in items) + "\\end{itemize}\n")


def R(key):  # noqa: N802
    return f"Figure @@REF:{key}@@"


_seen = []


def fig(name, caption, width=None, maxh=None):
    key = name[:-4]; _seen.append(key); assert ns["ORDER"][len(_seen) - 1] == key, f"figure order: {key} at position {len(_seen)}"  # noqa: F821
    h = f",height={maxh / 28.3465:.1f}cm" if maxh else ""
    emit("\n\\begin{figure}[H]\n\\centering\n\\includegraphics[width=\\linewidth" + h + ",keepaspectratio]{" + name + "}\n\\caption{" + tx(caption) + "}\n\\label{fig:" + key + "}\n\\end{figure}\n")


def table(rows, widths, head=True, fs=None):
    tot = sum(widths) / 28.3465; k = min(1.0, 16.6 / tot)
    cols = "".join(">{\\raggedright\\arraybackslash}p{%.2fcm}" % (w / 28.3465 * k - 0.25) for w in widths)
    s = "\n{\\footnotesize\\renewcommand{\\arraystretch}{1.15}\\arrayrulecolor{gray!45}\n\\begin{longtable}{" + cols + "}\n"
    for i, r in enumerate(rows):
        line = " & ".join(("\\textbf{" + tx(c) + "}") if (head and i == 0) else tx(c) for c in r)
        if head and i == 0:
            s += "\\rowcolor{blue!8}" + line + " \\\\\\hline\n\\endhead\n"
        else:
            s += line + " \\\\\\hline\n"
    emit(s + "\\end{longtable}}\n")


def eq(tex, where=None):
    emit("\n\\begin{equation}\n" + tex + "\n\\end{equation}\n")
    if where: emit("{\\small " + tx(sub(where)) + "}\n")


def sub(t): return t


class _Story(list):
    def append(self, x):
        if isinstance(x, _Break): emit("\n\\newpage\n")
        elif isinstance(x, _Space): emit("\\vspace{%dpt}\n" % round(x.h))
        elif isinstance(x, _Para): P(x.t, x.s)
        else: raise TypeError(type(x))


story = _Story()
ns = {"__name__": "report_tex", "__file__": str(ROOT / "src/report_pdf.py")}
exec(compile(head, "head", "exec"), ns)
for k_, v_ in dict(P=P, bullets=bullets, desc=desc, R=R, fig=fig, table=table, eq=eq, story=story, PageBreak=PageBreak, Spacer=Spacer, Paragraph=Paragraph, sub=sub, TEX=TEX).items():
    ns[k_] = v_
ns["_seen"] = _seen
exec(compile(body, "body", "exec"), ns)

PRE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}
\usepackage[a4paper,left=2.2cm,right=2.2cm,top=2cm,bottom=2.2cm]{geometry}
\usepackage{amsmath,amssymb}\usepackage{graphicx}\usepackage{float}\usepackage{longtable}\usepackage{array}\usepackage[table]{xcolor}
\usepackage{tcolorbox}\usepackage{enumitem}\usepackage{fancyhdr}\usepackage{titlesec}\usepackage{microtype}
\usepackage[font=footnotesize,labelfont=bf,textfont={color=gray}]{caption}\usepackage[hidelinks]{hyperref}
\graphicspath{{../../figures/}}
\definecolor{wlblue}{HTML}{1B6CA8}
\titleformat{\section}{\Large\bfseries\color{wlblue}}{}{0pt}{}\titleformat{\subsection}{\large\bfseries}{}{0pt}{}\titleformat{\subsubsection}{\normalsize\bfseries}{}{0pt}{}
\titlespacing*{\section}{0pt}{14pt}{8pt}\titlespacing*{\subsection}{0pt}{10pt}{4pt}\titlespacing*{\subsubsection}{0pt}{6pt}{2pt}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}\setlength{\emergencystretch}{2em}\setlength{\LTpre}{4pt}\setlength{\LTpost}{6pt}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}
\fancyfoot[L]{\footnotesize\color{gray} WL\_management report, 25 Dec 2026 (LaTeX). AI generated; review 1 by the project lead on 25 Dec 2026.}
\fancyfoot[R]{\footnotesize\color{gray}\thepage}
\title{WL\_management report}\author{AI assistant (Claude)}
\hypersetup{pdftitle={WL_management report, version 6 (AI generated, reviewed once)}}
\begin{document}
"""
out = ROOT / "documents/latex"; out.mkdir(exist_ok=True)
(out / "report.tex").write_text(PRE + "".join(TEX) + "\n\\end{document}\n")
print("wrote", out / "report.tex", len("".join(TEX)), "characters")

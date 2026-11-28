"""
omml_math.py — Native Microsoft Word OMML (<m:oMath>) Equation & Rich Inline Math Builder
=========================================================================================
Generates genuine Word native mathematical typography:
  - Display Equations (1)-(29) built as native OMML (<m:oMath>) XML trees with stacked
    summation limits (limLoc="undOvr"), true fractions, square roots, hats, overbars,
    auto-sizing delimiters, and Cambria Math typography.
  - Rich inline math run formatter converting inline subscripts/superscripts (e.g. λ_r,
    A_0, t_pub, α_{t+1}, ℝ^{30×36}, p_Holm, d_z, y_85) into native Word subscript and
    superscript runs while safely ignoring URLs, DOIs, and filenames.
"""

import re
from lxml import etree
from docx.shared import Pt

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _m(tag):
    return f"{{{M_NS}}}{tag}"


def _w(tag):
    return f"{{{W_NS}}}{tag}"


def _make_rpr(sz_half_pt=24, plain=False):
    """Build run properties for OMML Cambria Math."""
    elems = []
    if plain:
        rpr_m = etree.Element(_m("rPr"))
        sty = etree.SubElement(rpr_m, _m("sty"))
        sty.set(_m("val"), "p")
        elems.append(rpr_m)
    rpr_w = etree.Element(_w("rPr"))
    rf = etree.SubElement(rpr_w, _w("rFonts"))
    rf.set(_w("ascii"), "Cambria Math")
    rf.set(_w("hAnsi"), "Cambria Math")
    sz = etree.SubElement(rpr_w, _w("sz"))
    sz.set(_w("val"), str(sz_half_pt))
    szcs = etree.SubElement(rpr_w, _w("szCs"))
    szcs.set(_w("val"), str(sz_half_pt))
    elems.append(rpr_w)
    return elems


def mr(text, plain=False):
    """Create an OMML math run <m:r>."""
    el = etree.Element(_m("r"))
    for prop in _make_rpr(plain=plain):
        el.append(prop)
    t = etree.SubElement(el, _m("t"))
    if text.startswith(" ") or text.endswith(" "):
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    return el


def mop(text):
    """Upright operator/punctuation run."""
    return mr(text, plain=True)


def mfunc(name):
    """Upright Roman math function/word name (e.g. softmax, IDF, ln)."""
    return mr(name, plain=True)


def _wrap_e(children):
    e = etree.Element(_m("e"))
    if isinstance(children, (list, tuple)):
        for c in children:
            e.append(c)
    else:
        e.append(children)
    return e


def msub(base, sub_nodes):
    el = etree.Element(_m("sSub"))
    el.append(_wrap_e(base))
    sub = etree.SubElement(el, _m("sub"))
    for c in (sub_nodes if isinstance(sub_nodes, (list, tuple)) else [sub_nodes]):
        sub.append(c)
    return el


def msup(base, sup_nodes):
    el = etree.Element(_m("sSup"))
    el.append(_wrap_e(base))
    sup = etree.SubElement(el, _m("sup"))
    for c in (sup_nodes if isinstance(sup_nodes, (list, tuple)) else [sup_nodes]):
        sup.append(c)
    return el


def msubsup(base, sub_nodes, sup_nodes):
    el = etree.Element(_m("sSubSup"))
    el.append(_wrap_e(base))
    sub = etree.SubElement(el, _m("sub"))
    for c in (sub_nodes if isinstance(sub_nodes, (list, tuple)) else [sub_nodes]):
        sub.append(c)
    sup = etree.SubElement(el, _m("sup"))
    for c in (sup_nodes if isinstance(sup_nodes, (list, tuple)) else [sup_nodes]):
        sup.append(c)
    return el


def mfrac(num_nodes, den_nodes):
    el = etree.Element(_m("f"))
    num = etree.SubElement(el, _m("num"))
    for c in (num_nodes if isinstance(num_nodes, (list, tuple)) else [num_nodes]):
        num.append(c)
    den = etree.SubElement(el, _m("den"))
    for c in (den_nodes if isinstance(den_nodes, (list, tuple)) else [den_nodes]):
        den.append(c)
    return el


def mrad(body_nodes):
    el = etree.Element(_m("rad"))
    rpr = etree.SubElement(el, _m("radPr"))
    dh = etree.SubElement(rpr, _m("degHide"))
    dh.set(_m("val"), "1")
    etree.SubElement(el, _m("deg"))
    el.append(_wrap_e(body_nodes))
    return el


def mnary(sym, sub_nodes, sup_nodes, body_nodes):
    """N-ary summation with stacked under-over limits."""
    el = etree.Element(_m("nary"))
    npr = etree.SubElement(el, _m("naryPr"))
    ch = etree.SubElement(npr, _m("chr"))
    ch.set(_m("val"), sym)
    ll = etree.SubElement(npr, _m("limLoc"))
    ll.set(_m("val"), "undOvr")
    if sup_nodes is None:
        sh = etree.SubElement(npr, _m("supHide"))
        sh.set(_m("val"), "1")
    sub = etree.SubElement(el, _m("sub"))
    if sub_nodes is not None:
        for c in (sub_nodes if isinstance(sub_nodes, (list, tuple)) else [sub_nodes]):
            sub.append(c)
    sup = etree.SubElement(el, _m("sup"))
    if sup_nodes is not None:
        for c in (sup_nodes if isinstance(sup_nodes, (list, tuple)) else [sup_nodes]):
            sup.append(c)
    el.append(_wrap_e(body_nodes))
    return el


def mhat(base):
    el = etree.Element(_m("acc"))
    apr = etree.SubElement(el, _m("accPr"))
    ch = etree.SubElement(apr, _m("chr"))
    ch.set(_m("val"), "\u0302")
    el.append(_wrap_e(base))
    return el


def mbar(base):
    el = etree.Element(_m("acc"))
    apr = etree.SubElement(el, _m("accPr"))
    ch = etree.SubElement(apr, _m("chr"))
    ch.set(_m("val"), "\u0304")
    el.append(_wrap_e(base))
    return el


def mdelim(body_nodes, beg="(", end=")"):
    el = etree.Element(_m("d"))
    dpr = etree.SubElement(el, _m("dPr"))
    b = etree.SubElement(dpr, _m("begChr"))
    b.set(_m("val"), beg)
    e = etree.SubElement(dpr, _m("endChr"))
    e.set(_m("val"), end)
    el.append(_wrap_e(body_nodes))
    return el


def mnorm(body_nodes):
    return mdelim(body_nodes, beg="‖", end="‖")


def mabs(body_nodes):
    return mdelim(body_nodes, beg="|", end="|")


def omath(nodes):
    el = etree.Element(_m("oMath"))
    for n in nodes:
        el.append(n)
    return el


def build_equation_omml(eq_num):
    """Return an <m:oMath> XML node for display Equation (1)-(29)."""
    if eq_num == 1:
        num = [mr("f"), mdelim([mr("q"), mop(", "), mr("D")]), mop(" · "), mdelim([msub(mr("k"), mop("1")), mop(" + 1")])]
        den = [
            mr("f"), mdelim([mr("q"), mop(", "), mr("D")]), mop(" + "),
            msub(mr("k"), mop("1")), mop(" · "),
            mdelim([mop("1 − "), mr("b"), mop(" + "), mr("b"), mop(" · "), mfrac(mabs(mr("D")), mfunc("avgdl"))]),
        ]
        return omath([
            msub(mfunc("score"), mfunc("BM25")), mdelim([mr("D"), mop(", "), mr("Q")]), mop(" = "),
            mnary("∑", [mr("q"), mop(" ∈ "), mr("Q")], None, [
                mfunc("IDF"), mdelim(mr("q")), mop(" · "), mfrac(num, den),
            ]),
        ])

    if eq_num == 2:
        inner = mfrac(
            [mr("N"), mdelim(mr("t")), mop(" − "), mr("n"), mdelim([mr("q"), mop(", "), mr("t")]), mop(" + 0.5")],
            [mr("n"), mdelim([mr("q"), mop(", "), mr("t")]), mop(" + 0.5")],
        )
        return omath([
            mfunc("IDF"), mdelim(mr("q")), mop(" = "), mfunc("ln"),
            mdelim([inner, mop(" + 1")], beg="[", end="]"),
            mop(",   "),
            msub(mr("D"), mr("t")), mop(" = "),
            mdelim([msub(mr("D"), mr("j")), mop(" ∈ "), mr("D"), mop(" | "), msub(mr("t"), mfunc("pub")), mdelim(msub(mr("D"), mr("j"))), mop(" < "), mr("t")], beg="{", end="}"),
        ])

    if eq_num == 3:
        num = [mr("ϕ"), mdelim(mr("D")), mop(" · "), mr("ϕ"), mdelim(mr("Q"))]
        den = [msub(mnorm([mr("ϕ"), mdelim(mr("D"))]), mop("2")), mop(" · "), msub(mnorm([mr("ϕ"), mdelim(mr("Q"))]), mop("2"))]
        return omath([
            msub(mr("S"), mfunc("dense")), mdelim([mr("D"), mop(", "), mr("Q")]), mop(" = "), mfrac(num, den),
        ])

    if eq_num == 4:
        return omath([
            msub(mr("S"), mfunc("hybrid")), mop(" = "), msub(mr("λ"), mr("r")), mop(" · "),
            msub(mr("S"), mfunc("dense")), mop(" + "), mdelim([mop("1 − "), msub(mr("λ"), mr("r"))]),
            mop(" · "), msub(mr("S"), mfunc("BM25,norm")), mop(",   "), msub(mr("λ"), mr("r")), mop(" = 0.40"),
        ])

    if eq_num == 5:
        return omath([
            msub(mr("x"), mfunc("text")), mdelim(mr("t")), mop(" = "),
            mnary("∑", [mr("i"), mop("=1")], mr("K"), [
                msub(mr("w"), mr("i")), mop(" · "), mr("ϕ"), mdelim(msub(mr("D"), mr("i"))),
            ]),
            mop(",   "), msub(mr("w"), mr("i")), mop(" = "), mfunc("softmax"),
            mdelim(mfrac(msub(mr("S"), [mfunc("hybrid,"), mr("i")]), msub(mr("τ"), mr("r")))),
        ])

    if eq_num == 6:
        return omath([
            msub(mr("h"), mr("t")), mop(" = "),
            mdelim([msub(mr("h"), [mfunc("fwd,"), mr("t")]), mop(" ; "), msub(mr("h"), [mfunc("rev,"), mr("t")])], beg="[", end="]"),
            mop(" ∈ "), msup(mfunc("ℝ"), [mop("2"), msub(mr("d"), mr("h"))]),
            mop(",   "), msub(mr("d"), mr("h")), mop(" = 64"),
        ])

    if eq_num == 7:
        return omath([
            mr("Q"), mop(" = "), msub(mr("W"), mr("Q")), mop(" · "), msub(mr("h"), mr("t")), mop(" + "), msub(mr("b"), mr("Q")),
            mop(",   "), msub(mr("W"), mr("Q")), mop(" ∈ "),
            msup(mfunc("ℝ"), [msub(mr("d"), mr("k")), mop(" × 2"), msub(mr("d"), mr("h"))]),
            mop(" = "), msup(mfunc("ℝ"), mop("32 × 128")),
        ])

    if eq_num == 8:
        return omath([
            mr("K"), mop(" = "), msub(mr("W"), mr("K")), mop(" · "), msub(mr("x"), mfunc("text")), mop(" + "), msub(mr("b"), mr("K")),
            mop(",   "), msub(mr("W"), mr("K")), mop(" ∈ "),
            msup(mfunc("ℝ"), [msub(mr("d"), mr("k")), mop(" × "), msub(mr("d"), mr("e"))]),
            mop(" = "), msup(mfunc("ℝ"), mop("32 × 384")),
        ])

    if eq_num == 9:
        return omath([
            mr("V"), mop(" = "), msub(mr("W"), mr("V")), mop(" · "), msub(mr("x"), mfunc("text")), mop(" + "), msub(mr("b"), mr("V")),
            mop(",   "), msub(mr("W"), mr("V")), mop(" ∈ "),
            msup(mfunc("ℝ"), [msub(mr("d"), mr("k")), mop(" × "), msub(mr("d"), mr("e"))]),
            mop(" = "), msup(mfunc("ℝ"), mop("32 × 384")),
        ])

    if eq_num == 10:
        return omath([
            mr("A"), mop(" = "), mfunc("softmax"),
            mdelim(mfrac([mr("Q"), msup(mr("K"), mr("T"))], mrad(msub(mr("d"), mr("k"))))),
            mop(" ∈ "), msup(mfunc("ℝ"), [mr("B"), mop(" × "), mr("T")]),
        ])

    if eq_num == 11:
        return omath([
            mr("C"), mop(" = "), mr("A"), mop(" · "), mr("V"), mop(" ∈ "),
            msup(mfunc("ℝ"), [mr("B"), mop(" × "), msub(mr("d"), mr("k"))]),
        ])

    if eq_num == 12:
        return omath([
            msub(mr("z"), mr("t")), mop(" = "), mfunc("LayerNorm"),
            mdelim([msub(mr("W"), mr("c")), mop(" · "), mdelim([msub(mr("h"), mr("t")), mop(" ; "), mr("C")], beg="[", end="]"), mop(" + "), msub(mr("b"), mr("c"))]),
            mop(",   "), msub(mr("W"), mr("c")), mop(" ∈ "),
            msup(mfunc("ℝ"), [msub(mr("d"), mr("h")), mop(" × (2"), msub(mr("d"), mr("h")), mop(" + "), msub(mr("d"), mr("k")), mop(")")]),
        ])

    if eq_num == 13:
        diff = mdelim([mr("y"), mop(" − "), mhat(mr("y"))])
        abs_diff = mabs([mr("y"), mop(" − "), mhat(mr("y"))])
        return omath([
            msub(mr("L"), mfunc("Huber")), mdelim([mr("y"), mop(", "), mhat(mr("y"))]), mop(" = "),
            mop("0.5"), msup(diff, mop("2")), mop("  ("), abs_diff, mop(" ≤ "), mr("δ"), mop(");   "),
            mr("δ"), mdelim([mabs([mr("y"), mop(" − "), mhat(mr("y"))]), mop(" − 0.5"), mr("δ")]), mop("  ("), abs_diff, mop(" > "), mr("δ"), mop(")"),
        ])

    if eq_num == 14:
        ind = mdelim([msub(mr("P"), mr("b")), mop(" > 25 ∧ "), mhat(mr("y")), mop(" < "), mr("y")])
        return omath([
            msub(mr("L"), mfunc("precip")), mop(" = "),
            mfrac(mop("1"), mr("B")),
            mnary("∑", [mr("b"), mop("=1")], mr("B"), [
                mfunc("𝕀"), ind, mop(" · "), msup(mdelim([mr("y"), mop(" − "), mhat(mr("y"))]), mop("2")),
                mop(" · "), mdelim(mfrac(msub(mr("P"), mr("b")), mop("50"))),
            ]),
        ])

    if eq_num == 15:
        return omath([
            msub(mr("L"), mfunc("peak")), mop(" = "),
            msub(mr("w"), mfunc("peak")), mop(" · "),
            msup(mdelim([msub(mr("y"), mr("t")), mop(" − "), msub(mhat(mr("y")), mr("t"))]), mop("2")),
            mop(" · "), mfunc("𝕀"), mdelim([msub(mr("y"), mr("t")), mop(" ≥ "), msub(mr("y"), mop("95"))]),
        ])

    if eq_num == 16:
        return omath([
            msub(mr("L"), mfunc("total")), mop(" = "),
            msub(mr("L"), mfunc("Huber")), mop(" + "),
            msub(mr("λ"), mr("P")), msub(mr("L"), mfunc("precip")), mop(" + "),
            msub(mr("λ"), mfunc("peak")), msub(mr("L"), mfunc("peak")), mop(" + "),
            msub(mr("λ"), mr("w")), msubsup(mnorm(mr("W")), mop("2"), mop("2")),
        ])

    if eq_num == 17:
        return omath([
            msub(mr("L"), mfunc("cont")), mop(" = "),
            msub(mr("L"), mfunc("Huber,c")),
            mdelim([mfunc("max"), mdelim([mop("0, −Δ"), msub(mr("y"), [mr("t"), mop("+1")])])]),
            mop(",   Δ"), msub(mr("y"), [mr("t"), mop("+1")]), mop(" = "),
            msub(mhat(mr("y")), [mr("t"), mop("+1")]), mop(" − "), msub(mr("y"), mr("t")),
        ])

    if eq_num == 18:
        num = mnary("∑", [mr("t"), mop("=1")], mr("N"), [
            msup(mdelim([msub(mr("y"), mr("t")), mop(" − "), msub(mhat(mr("y")), mr("t"))]), mop("2")),
        ])
        den = mnary("∑", [mr("t"), mop("=1")], mr("N"), [
            msup(mdelim([msub(mr("y"), mr("t")), mop(" − "), mbar(mr("y"))]), mop("2")),
        ])
        return omath([
            mfunc("NSE"), mop(" = 1 − "), mfrac(num, den),
        ])

    if eq_num == 19:
        rad_body = [
            msup(mdelim([mr("r"), mop(" − 1")]), mop("2")), mop(" + "),
            msup(mdelim([mr("β"), mop(" − 1")]), mop("2")), mop(" + "),
            msup(mdelim([mr("γ"), mop(" − 1")]), mop("2")),
        ]
        return omath([
            mfunc("KGE'-2012"), mop(" = 1 − "), mrad(rad_body),
            mop(",   "), mr("γ"), mop(" = "),
            mfrac(mfrac(mhat(mr("σ")), mhat(mr("μ"))), mfrac(mr("σ"), mr("μ"))),
        ])

    if eq_num == 20:
        rmse_inner = [
            mfrac(mop("1"), mr("N")),
            mnary("∑", [mr("t"), mop("=1")], mr("N"), [
                msup(mdelim([msub(mr("y"), mr("t")), mop(" − "), msub(mhat(mr("y")), mr("t"))]), mop("2")),
            ]),
        ]
        mae_inner = [
            mfrac(mop("1"), mr("N")),
            mnary("∑", [mr("t"), mop("=1")], mr("N"), [
                mabs([msub(mr("y"), mr("t")), mop(" − "), msub(mhat(mr("y")), mr("t"))]),
            ]),
        ]
        return omath([
            mfunc("RMSE"), mop(" = "), mrad(rmse_inner),
            mop(",   "), mfunc("MAE"), mop(" = "), *mae_inner,
        ])

    if eq_num == 21:
        return omath([
            msub(mr("s"), mr("i")), mop(" = "), mabs([msub(mr("y"), mr("i")), mop(" − "), msub(mhat(mr("y")), mr("i"))]),
            mop(" ∈ "), msub(mfunc("ℝ"), mop("+")),
        ])

    if eq_num == 22:
        ceil_exp = mdelim([mdelim([mr("n"), mop(" + 1")]), mdelim([mop("1 − "), mr("α")])], beg="⌈", end="⌉")
        return omath([
            msub(mr("q"), [mop("1−"), mr("α")]), mop(" = "), mfunc("Quantile"),
            mdelim([msub(mr("s"), mop("1:n")), mop(", "), mfrac(ceil_exp, mr("n"))]),
        ])

    if eq_num == 23:
        return omath([
            msub(mr("α"), [mr("t"), mop("+1")]), mop(" = "), msub(mr("α"), mr("t")), mop(" + "),
            mr("γ"), mdelim([mr("α"), mop(" − "), msub(mfunc("err"), mr("t"))]),
            mop(",   "), msub(mfunc("err"), mr("t")), mop(" = "),
            mfunc("𝕀"), mdelim([msub(mr("y"), mr("t")), mop(" ∉ "), msub(mr("C"), mr("t"))]),
            mop(",   "), mr("γ"), mop(" = 0.005"),
        ])

    if eq_num == 24:
        return omath([
            msub(mr("C"), mr("t")), mop(" = "),
            mdelim([
                msub(mhat(mr("y")), mr("t")), mop(" − "), msub(mr("q"), [mop("1−"), msub(mr("α"), mr("t"))]),
                mop(",  "),
                msub(mhat(mr("y")), mr("t")), mop(" + "), msub(mr("q"), [mop("1−"), msub(mr("α"), mr("t"))]),
            ], beg="[", end="]"),
        ])

    if eq_num == 25:
        return omath([
            msub(mr("W"), mr("t")), mop(" = 2 · "), msub(mr("q"), [mop("1−"), msub(mr("α"), mr("t"))]),
        ])

    if eq_num == 26:
        return omath([
            msub(mfunc("IS"), mr("α")), mdelim([mr("l"), mop(", "), mr("u"), mop(", "), mr("y")]), mop(" = "),
            mdelim([mr("u"), mop(" − "), mr("l")]), mop(" + "),
            mfrac(mop("2"), mr("α")), mdelim([mr("l"), mop(" − "), mr("y")]), mfunc("𝕀"), mdelim([mr("y"), mop(" < "), mr("l")]),
            mop(" + "),
            mfrac(mop("2"), mr("α")), mdelim([mr("y"), mop(" − "), mr("u")]), mfunc("𝕀"), mdelim([mr("y"), mop(" > "), mr("u")]),
        ])

    if eq_num == 27:
        return omath([
            msub(mhat(mr("y")), mfunc("blend")), mop(" = "),
            mnary("∑", [mr("m"), mop("=1")], mr("M"), [
                msub(mr("w"), mr("m")), mop(" · "), msub(mhat(mr("y")), mr("m")),
            ]),
            mop(",   "), mr("w"), mop(" = [0.40 HGB, 0.30 ET, 0.20 HydroRAG, 0.10 MLP]"),
        ])

    if eq_num == 28:
        return omath([
            mr("W"), mop(" = "),
            mnary("∑", [mr("i"), mop("=1")], msub(mr("N"), mr("r")), [
                mfunc("sgn"), mdelim(msub(mr("d"), mr("i"))), mop(" · "), msub(mr("R"), mr("i")),
            ]),
            mop(",   "), mr("z"), mop(" = "),
            mfrac([mr("W"), mop(" − 0.5")], msub(mr("σ"), mr("W"))),
        ])

    if eq_num == 29:
        hln_rad = mrad(mfrac([mr("N"), mop(" + 1 − 2"), mr("h"), mop(" + "), mfrac([mr("h"), mdelim([mr("h"), mop(" − 1")])], mr("N"))], mr("N")))
        stat_frac = mfrac(mbar(mr("d")), mrad(mfrac([mhat(mr("V")), mdelim(mbar(mr("d")))], mr("N"))))
        return omath([
            msup(mfunc("DM"), mop("*")), mop(" = "), hln_rad, mop(" · "), stat_frac,
        ])

    raise ValueError(f"Unsupported equation number: {eq_num}")


# ---------------------------------------------------------------------------
# Inline Math Rich-Run Formatter (eliminates raw '_' and '^' in prose/tables)
# ---------------------------------------------------------------------------

# Match math tokens containing _{...}, _x, ^{...}, ^x, or Unicode superscripts
# while skipping URLs, DOIs, or snake_case file/identifier names.
_INLINE_TOKEN_RE = re.compile(
    r"(?<!\w)(?:"
    r"ℝ\^\{[^}]+\}|ℝ³⁶|10⁻⁴|m³/s|σ²|ȳ|d̄|"
    r"10\^(?:\{[^}]+\}|[0-9+-]+)|"
    r"[A-Za-zα-ωΑ-ΩΔŷ][A-Za-z0-9α-ωΑ-Ω]*(?:_\{[^}]+\}|_[A-Za-z0-9,−+-]+|\^\{[^}]+\}|\^[A-Za-z0-9*]+)+"
    r")(?!\w)"
)

_SKIP_PREFIXES = (
    "http", "doi", "HydroRAG_", "Figure_", "Table_", "S1_", "PLOS_",
    "daily_", "Applied_", "EMDAT_", "Neural_", "p_value",
)


def _normalize_hat_char(s):
    """Replace ŷ / ŷ with proper combining circumflex if needed."""
    return s.replace("ŷ", "y\u0302")


def _emit_run(p, text, font_name, font_size, bold=False, italic=False, color_rgb=None, sub=False, sup=False):
    if not text:
        return
    r = p.add_run(text)
    r.font.name = font_name
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.italic = italic
    if sub:
        r.font.subscript = True
    if sup:
        r.font.superscript = True
    if color_rgb is not None:
        r.font.color.rgb = color_rgb


def _render_math_token(p, token, font_name, font_size, bold, italic, color_rgb):
    """Render an inline math token with true Word subscript/superscript runs."""
    # Pre-mapped compact Unicode shortcuts -> native Word superscripts
    if token == "ℝ³⁶":
        _emit_run(p, "ℝ", font_name, font_size, bold=bold, italic=False, color_rgb=color_rgb)
        _emit_run(p, "36", font_name, font_size, bold=bold, italic=False, color_rgb=color_rgb, sup=True)
        return
    if token == "10⁻⁴":
        _emit_run(p, "10", font_name, font_size, bold=bold, italic=False, color_rgb=color_rgb)
        _emit_run(p, "−4", font_name, font_size, bold=bold, italic=False, color_rgb=color_rgb, sup=True)
        return
    if token == "m³/s":
        _emit_run(p, "m", font_name, font_size, bold=bold, italic=False, color_rgb=color_rgb)
        _emit_run(p, "3", font_name, font_size, bold=bold, italic=False, color_rgb=color_rgb, sup=True)
        _emit_run(p, "/s", font_name, font_size, bold=bold, italic=False, color_rgb=color_rgb)
        return
    if token == "σ²":
        _emit_run(p, "σ", font_name, font_size, bold=bold, italic=True, color_rgb=color_rgb)
        _emit_run(p, "2", font_name, font_size, bold=bold, italic=False, color_rgb=color_rgb, sup=True)
        return

    # Parse base followed by _sub and/or ^sup segments
    m = re.match(r"^([^_^]+)((?:_\{[^}]+\}|_[A-Za-z0-9,−+-]+|\^\{[^}]+\}|\^[A-Za-z0-9*]+)+)$", token)
    if not m:
        _emit_run(p, _normalize_hat_char(token), font_name, font_size, bold=bold, italic=italic, color_rgb=color_rgb)
        return

    base, mods = m.group(1), m.group(2)
    base_is_upright = base.isdigit() or base in {"ℝ", "NSE", "RMSE", "MAE", "KGE", "DM", "S"} or (base.startswith("Δ") and len(base) > 2)
    _emit_run(
        p,
        _normalize_hat_char(base),
        font_name,
        font_size,
        bold=bold,
        italic=(False if base_is_upright else True),
        color_rgb=color_rgb,
    )

    for seg in re.finditer(r"([_^])(?:\{([^}]+)\}|([A-Za-z0-9,−+-/*]+))", mods):
        kind = seg.group(1)
        val = seg.group(2) if seg.group(2) is not None else seg.group(3)
        val = val.replace("_", ", ")
        is_sub = kind == "_"
        is_sup = kind == "^"
        # Nested sub inside sup (e.g. ℝ^{d_h}) -> keep readable without raw '_'
        if is_sup and "_" in val:
            val = re.sub(r"_([A-Za-z0-9]+)", r"\1", val)
        _emit_run(
            p,
            _normalize_hat_char(val),
            font_name,
            font_size,
            bold=bold,
            italic=False if (val.isdigit() or val in {"Holm", "test", "Full", "Variant", "pub", "T", "*"}) else True,
            color_rgb=color_rgb,
            sub=is_sub,
            sup=is_sup,
        )


def add_rich_math_runs(p, text, font_name="Times New Roman", font_size=12.0, bold=False, italic=False, color_rgb=None):
    """Append runs to paragraph `p`, formatting inline math terms with true subscripts/superscripts."""
    # Split around URLs/DOIs first so URLs are never altered
    url_split = re.split(r"(https?://\S+)", text)
    for chunk in url_split:
        if not chunk:
            continue
        if chunk.startswith("http://") or chunk.startswith("https://"):
            _emit_run(p, chunk, font_name, font_size, bold=bold, italic=italic, color_rgb=color_rgb)
            continue

        pos = 0
        for m in _INLINE_TOKEN_RE.finditer(chunk):
            tok = m.group(0)
            if any(tok.startswith(pref) for pref in _SKIP_PREFIXES):
                continue
            if m.start() > pos:
                _emit_run(p, _normalize_hat_char(chunk[pos:m.start()]), font_name, font_size, bold=bold, italic=italic, color_rgb=color_rgb)
            _render_math_token(p, tok, font_name, font_size, bold=bold, italic=italic, color_rgb=color_rgb)
            pos = m.end()
        if pos < len(chunk):
            _emit_run(p, _normalize_hat_char(chunk[pos:]), font_name, font_size, bold=bold, italic=italic, color_rgb=color_rgb)

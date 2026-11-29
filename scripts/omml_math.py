"""
omml_math.py — Native Microsoft Word OMML (<m:oMath>) Equation & Rich Inline Math Builder
=========================================================================================
Generates genuine Word native mathematical typography strictly synchronized 1-to-1 with
Table 4 (Table_4_Equations_Summary.csv) and the implemented PyTorch/NumPy codebase
(src/hydrorag_torch.py, src/hydrorag_net.py, src/train_models.py):
  - Eqs (1)-(3):  Hybrid Dense-Sparse Retrieval & Causal Point-in-Time BM25 IDF
  - Eqs (4)-(9):  Forward Uni-Directional LSTM Sequence Encoder (d_h = 64)
  - Eq (10):      Layer Normalization (d = 64)
  - Eqs (11)-(13): Cross-Modal Temporal Attention Fusion (CM-TAF; Q from Z_RAG, K/V from Z_TS)
  - Eqs (14)-(18): Multi-Objective Huber + Hydrological Losses & Rate Damper
  - Eq (19):      Convex Multi-Model Blending Ensemble
  - Eqs (20)-(21): Split Conformal Order Statistic & Adaptive Conformal Inference (ACI)
  - Eqs (22)-(26): Hydrological Evaluation Metrics (NSE, KGE'-2012, RMSE/NRMSE, MAE, |PE|%)
  - Eqs (27)-(29): Statistical Tests (HLN Diebold-Mariano, Wilcoxon + MBB, Holm-Bonferroni)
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


def mtilde(base):
    el = etree.Element(_m("acc"))
    apr = etree.SubElement(el, _m("accPr"))
    ch = etree.SubElement(apr, _m("chr"))
    ch.set(_m("val"), "\u0303")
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
    """Return an <m:oMath> XML node for display Equation (1)-(29) matching Table 4 & code."""
    if eq_num == 1:
        cos_frac = mfrac(
            [msub(mr("e"), mr("q")), mop(" · "), msub(mr("e"), mr("d"))],
            [mnorm(msub(mr("e"), mr("q"))), mop(" · "), mnorm(msub(mr("e"), mr("d")))],
        )
        return omath([
            msub(mfunc("Score"), mfunc("hybrid")), mdelim([mr("q"), mop(", "), mr("d")]), mop(" = "),
            msub(mr("λ"), mr("r")), mop(" · "), msub(mfunc("Score"), mfunc("BM25")), mdelim([mr("q"), mop(", "), mr("d")]),
            mop(" + "), mdelim([mop("1 − "), msub(mr("λ"), mr("r"))]), mop(" · "), cos_frac,
            mop(",   "), msub(mr("λ"), mr("r")), mop(" = 0.40"),
        ])

    if eq_num == 2:
        inner = mfrac(
            [msub(mr("N"), mr("t")), mop(" − "), msub(mr("n"), mr("t")), mdelim(mr("w")), mop(" + 0.5")],
            [msub(mr("n"), mr("t")), mdelim(mr("w")), mop(" + 0.5")],
        )
        return omath([
            msub(mfunc("IDF"), mr("t")), mdelim(mr("w")), mop(" = "), mfunc("ln"),
            mdelim([inner, mop(" + 1")]),
            mop(",   "),
            msub(mr("D"), mr("t")), mop(" = "),
            mdelim([msub(mr("d"), mr("j")), mop(" ∈ "), mr("D"), mop(" | "), msub(mr("t"), mfunc("pub")), mdelim(msub(mr("d"), mr("j"))), mop(" < "), mr("t")], beg="{", end="}"),
        ])

    if eq_num == 3:
        avg_emb = [mfrac(mop("1"), mr("k")), mnary("∑", [mr("i"), mop("=1")], mr("k"), [msub(mr("e"), [mr("d"), mop("("), mr("i"), mop(")")])])]
        return omath([
            msub(mr("Z"), mfunc("RAG")), mop(" = "), mfunc("ReLU"),
            mdelim([msub(mr("W"), mfunc("txt")), mop(" · "), mdelim(avg_emb, beg="[", end="]"), mop(" + "), msub(mr("b"), mfunc("txt"))]),
            mop(" ∈ "), msup(mfunc("ℝ"), [mr("B"), mop(" × "), msub(mr("d"), mr("h"))]),
        ])

    if eq_num == 4:
        return omath([
            msub(mr("f"), mr("τ")), mop(" = "), mr("σ"),
            mdelim([msub(mr("W"), mr("f")), msub(mr("x"), mr("τ")), mop(" + "), msub(mr("U"), mr("f")), msub(mr("h"), [mr("τ"), mop("−1")]), mop(" + "), msub(mr("b"), mr("f"))]),
        ])

    if eq_num == 5:
        return omath([
            msub(mr("i"), mr("τ")), mop(" = "), mr("σ"),
            mdelim([msub(mr("W"), mr("i")), msub(mr("x"), mr("τ")), mop(" + "), msub(mr("U"), mr("i")), msub(mr("h"), [mr("τ"), mop("−1")]), mop(" + "), msub(mr("b"), mr("i"))]),
        ])

    if eq_num == 6:
        return omath([
            msub(mtilde(mr("c")), mr("τ")), mop(" = "), mfunc("tanh"),
            mdelim([msub(mr("W"), mr("c")), msub(mr("x"), mr("τ")), mop(" + "), msub(mr("U"), mr("c")), msub(mr("h"), [mr("τ"), mop("−1")]), mop(" + "), msub(mr("b"), mr("c"))]),
        ])

    if eq_num == 7:
        return omath([
            msub(mr("c"), mr("τ")), mop(" = "),
            msub(mr("f"), mr("τ")), mop(" ⊙ "), msub(mr("c"), [mr("τ"), mop("−1")]),
            mop(" + "),
            msub(mr("i"), mr("τ")), mop(" ⊙ "), msub(mtilde(mr("c")), mr("τ")),
        ])

    if eq_num == 8:
        return omath([
            msub(mr("o"), mr("τ")), mop(" = "), mr("σ"),
            mdelim([msub(mr("W"), mr("o")), msub(mr("x"), mr("τ")), mop(" + "), msub(mr("U"), mr("o")), msub(mr("h"), [mr("τ"), mop("−1")]), mop(" + "), msub(mr("b"), mr("o"))]),
        ])

    if eq_num == 9:
        return omath([
            msub(mr("h"), mr("τ")), mop(" = "),
            msub(mr("o"), mr("τ")), mop(" ⊙ "), mfunc("tanh"), mdelim(msub(mr("c"), mr("τ"))),
            mop(" ∈ "), msup(mfunc("ℝ"), mop("64")),
            mop(",   "), mr("τ"), mop(" = 1, …, "), mr("T"), mop(" ("), mr("T"), mop(" = 30)"),
        ])

    if eq_num == 10:
        mean_sum = [mfrac(mop("1"), mr("d")), mnary("∑", [mr("j"), mop("=1")], mr("d"), [msub(mr("u"), mr("j"))])]
        var_sum = [mfrac(mop("1"), mr("d")), mnary("∑", [mr("j"), mop("=1")], mr("d"), [msup(mdelim([msub(mr("u"), mr("j")), mop(" − "), mr("μ")]), mop("2"))])]
        return omath([
            mfunc("LayerNorm"), mdelim(mr("u")), mop(" = "),
            mfrac([mr("u"), mop(" − "), mr("μ")], mrad([msup(mr("σ"), mop("2")), mop(" + "), mr("ε")])),
            mop(",   "), mr("μ"), mop(" = "), *mean_sum,
            mop(",   "), msup(mr("σ"), mop("2")), mop(" = "), *var_sum,
        ])

    if eq_num == 11:
        return omath([
            mr("Q"), mop(" = "), msub(mr("Z"), mfunc("RAG")), msub(mr("W"), mr("Q")), mop(" ∈ "), msup(mfunc("ℝ"), [mr("B"), mop(" × "), msub(mr("d"), mr("k"))]),
            mop(",   "),
            mr("K"), mop(" = "), msub(mr("Z"), mfunc("TS")), msub(mr("W"), mr("K")), mop(" ∈ "), msup(mfunc("ℝ"), [mr("B"), mop(" × "), mr("T"), mop(" × "), msub(mr("d"), mr("k"))]),
            mop(",   "),
            mr("V"), mop(" = "), msub(mr("Z"), mfunc("TS")), msub(mr("W"), mr("V")), mop(" ∈ "), msup(mfunc("ℝ"), [mr("B"), mop(" × "), mr("T"), mop(" × "), msub(mr("d"), mr("v"))]),
        ])

    if eq_num == 12:
        return omath([
            mr("A"), mop(" = "), mfunc("softmax"),
            mdelim(mfrac([mr("Q"), msup(mr("K"), mr("T"))], mrad(msub(mr("d"), mr("k"))))),
            mop(" ∈ "), msup(mfunc("ℝ"), [mr("B"), mop(" × "), mr("T")]),
            mop(",   "), msub(mr("d"), mr("k")), mop(" = 32"),
        ])

    if eq_num == 13:
        return omath([
            mr("C"), mop(" = "),
            mnary("∑", [mr("τ"), mop("=1")], mr("T"), [msub(mr("A"), mr("τ")), msub(mr("V"), mr("τ"))]),
            mop(" ∈ "), msup(mfunc("ℝ"), [mr("B"), mop(" × "), mop("64")]),
            mop(",   "),
            msub(mr("Z"), mfunc("fused")), mop(" = "), mfunc("LayerNorm"),
            mdelim([msub(mr("h"), mr("T")), mop(" + "), mr("γ"), mr("C")]),
        ])

    if eq_num == 14:
        diff = mdelim([msub(mr("y"), [mr("t"), mop("+1")]), mop(" − "), msub(mhat(mr("y")), [mr("t"), mop("+1")])])
        abs_e = mabs(mr("e"))
        return omath([
            msub(mr("L"), mfunc("Huber")), mdelim(mr("e")), mop(" = "),
            mop("0.5"), msup(mr("e"), mop("2")), mop("  ("), abs_e, mop(" ≤ "), mr("δ"), mop(");   "),
            mr("δ"), mdelim([mabs(mr("e")), mop(" − 0.5"), mr("δ")]), mop("  ("), abs_e, mop(" > "), mr("δ"), mop("),   "),
            mr("e"), mop(" = "), diff,
        ])

    if eq_num == 15:
        ind = mdelim([msub(mr("P"), mr("b")), mop(" > 25 ∧ "), msub(mhat(mr("y")), [mr("t"), mop("+1")]), mop(" < "), msub(mr("y"), [mr("t"), mop("+1")])])
        return omath([
            msub(mr("L"), mfunc("precip")), mop(" = "),
            mfrac(mop("1"), mr("B")),
            mnary("∑", [mr("b"), mop("=1")], mr("B"), [
                mfunc("𝕀"), ind, mop(" · "), msup(mdelim([msub(mr("y"), [mr("t"), mop("+1")]), mop(" − "), msub(mhat(mr("y")), [mr("t"), mop("+1")])]), mop("2")),
                mop(" · "), mdelim(mfrac(msub(mr("P"), mr("b")), mop("50"))),
            ]),
        ])

    if eq_num == 16:
        return omath([
            msub(mr("L"), mfunc("peak")), mop(" = "),
            mfrac(mop("1"), mr("B")),
            mnary("∑", [mr("b"), mop("=1")], mr("B"), [
                mfunc("𝕀"), mdelim([msub(mr("y"), [mr("t"), mop("+1")]), mop(" > "), msub(mr("y"), mop("85%"))]),
                mop(" · "), msup(mdelim([msub(mhat(mr("y")), [mr("t"), mop("+1")]), mop(" − "), msub(mr("y"), [mr("t"), mop("+1")])]), mop("2")),
            ]),
        ])

    if eq_num == 17:
        return omath([
            msub(mr("L"), mfunc("total")), mop(" = "),
            msub(mr("L"), mfunc("Huber")), mop(" + "),
            msub(mr("λ"), mfunc("precip")), msub(mr("L"), mfunc("precip")), mop(" + "),
            msub(mr("λ"), mfunc("peak")), msub(mr("L"), mfunc("peak")),
            mop(",   "), msub(mr("λ"), mfunc("precip")), mop(" = 0.20,  "), msub(mr("λ"), mfunc("peak")), mop(" = 0.15"),
        ])

    if eq_num == 18:
        return omath([
            msubsup(mhat(mr("y")), [mr("t"), mop("+1")], mfunc("filt")), mop(" = "),
            mop("0.98 "), msub(mhat(mr("y")), mr("t")), mop("  ("),
            msub(mr("P"), mfunc("eff")), mop(" > 25 ∧ "), msub(mhat(mr("y")), [mr("t"), mop("+1")]), mop(" < 0.95 "), msub(mhat(mr("y")), mr("t")),
            mop(");   "), msub(mhat(mr("y")), [mr("t"), mop("+1")]), mop("  (else)"),
        ])

    if eq_num == 19:
        return omath([
            msubsup(mhat(mr("y")), [mr("t"), mop("+1")], mfunc("ens")), mop(" = "),
            mnary("∑", [mr("m"), mop("=1")], mop("4"), [
                msub(mr("w"), mr("m")), msup(mhat(mr("y")), mdelim(mr("m"))),
            ]),
            mop(" = 0.40 "), msup(mhat(mr("y")), mfunc("HGB")),
            mop(" + 0.30 "), msup(mhat(mr("y")), mfunc("ET")),
            mop(" + 0.20 "), msup(mhat(mr("y")), mfunc("HydroRAG")),
            mop(" + 0.10 "), msup(mhat(mr("y")), mfunc("MLP")),
        ])

    if eq_num == 20:
        ceil_exp = mdelim([mdelim([msub(mr("n"), mfunc("cal")), mop(" + 1")]), mdelim([mop("1 − "), mr("α")])], beg="⌈", end="⌉")
        return omath([
            mr("k"), mop(" = "), ceil_exp,
            mop(",   "), msub(mhat(mr("q")), [mop("1−"), mr("α")]), mop(" = "), msub(mr("s"), mdelim(mr("k"))),
            mop(",   "), msub(mr("C"), [mop("1−"), mr("α")]), mdelim(mr("x")), mop(" = "),
            mdelim([
                msub(mhat(mr("y")), [mr("t"), mop("+1")]), mop(" − "), msub(mhat(mr("q")), [mop("1−"), mr("α")]),
                mop(", "),
                msub(mhat(mr("y")), [mr("t"), mop("+1")]), mop(" + "), msub(mhat(mr("q")), [mop("1−"), mr("α")]),
            ], beg="[", end="]"),
        ])

    if eq_num == 21:
        lo_clip = mfrac(mop("1"), [msub(mr("n"), mfunc("cal")), mop(" + 1")])
        hi_clip = mfrac(msub(mr("n"), mfunc("cal")), [msub(mr("n"), mfunc("cal")), mop(" + 1")])
        return omath([
            msub(mr("α"), [mr("t"), mop("+1")]), mop(" = "), mfunc("clip"),
            mdelim([
                msub(mr("α"), mr("t")), mop(" + "), msub(mr("γ"), mfunc("ACI")), mdelim([mr("α"), mop(" − "), msub(mfunc("err"), mr("t"))]),
                mop(", "), lo_clip, mop(", "), hi_clip,
            ]),
            mop(",   "), msub(mfunc("err"), mr("t")), mop(" = "),
            mfunc("𝕀"), mdelim([msub(mr("y"), mr("t")), mop(" ∉ "), msub(mr("C"), msub(mr("α"), mr("t"))), mdelim(msub(mr("x"), mr("t")))]),
        ])

    if eq_num == 22:
        num = mnary("∑", [mr("t"), mop("=1")], mr("N"), [
            msup(mdelim([msub(mr("y"), mr("t")), mop(" − "), msub(mhat(mr("y")), mr("t"))]), mop("2")),
        ])
        den = mnary("∑", [mr("t"), mop("=1")], mr("N"), [
            msup(mdelim([msub(mr("y"), mr("t")), mop(" − "), mbar(mr("y"))]), mop("2")),
        ])
        return omath([
            mfunc("NSE"), mop(" = 1 − "), mfrac(num, den),
        ])

    if eq_num == 23:
        rad_body = [
            msup(mdelim([mr("r"), mop(" − 1")]), mop("2")), mop(" + "),
            msup(mdelim([mr("β"), mop(" − 1")]), mop("2")), mop(" + "),
            msup(mdelim([mr("γ"), mop(" − 1")]), mop("2")),
        ]
        return omath([
            mfunc("KGE'-2012"), mop(" = 1 − "), mrad(rad_body),
            mop(",   "), mr("γ"), mop(" = "),
            mfrac(mfrac(msub(mr("σ"), mhat(mr("y"))), msub(mr("μ"), mhat(mr("y")))), mfrac(msub(mr("σ"), mr("y")), msub(mr("μ"), mr("y")))),
        ])

    if eq_num == 24:
        rmse_inner = [
            mfrac(mop("1"), mr("N")),
            mnary("∑", [mr("t"), mop("=1")], mr("N"), [
                msup(mdelim([msub(mr("y"), mr("t")), mop(" − "), msub(mhat(mr("y")), mr("t"))]), mop("2")),
            ]),
        ]
        return omath([
            mfunc("RMSE"), mop(" = "), mrad(rmse_inner),
            mop(",   "), mfunc("NRMSE"), mop(" = "), mfrac(mfunc("RMSE"), msub(mr("σ"), mr("y"))), mop(" = "), mrad([mop("1 − "), mfunc("NSE")]),
        ])

    if eq_num == 25:
        return omath([
            mfunc("MAE"), mop(" = "), mfrac(mop("1"), mr("N")),
            mnary("∑", [mr("t"), mop("=1")], mr("N"), [
                mabs([msub(mr("y"), mr("t")), mop(" − "), msub(mhat(mr("y")), mr("t"))]),
            ]),
        ])

    if eq_num == 26:
        return omath([
            mabs(mfunc("PE")), mop(" = "),
            mabs(mfrac([msub(mhat(mr("y")), mfunc("peak")), mop(" − "), msub(mr("y"), mfunc("peak"))], msub(mr("y"), mfunc("peak")))),
            mop(" × 100%"),
        ])

    if eq_num == 27:
        hln_rad = mrad(mfrac([mr("N"), mop(" + 1 − 2"), mr("h"), mop(" + "), mfrac([mr("h"), mdelim([mr("h"), mop(" − 1")])], mr("N"))], mr("N")))
        stat_frac = mfrac(mbar(mr("d")), mrad(mfrac([mhat(mr("V")), mdelim(mbar(mr("d")))], mr("N"))))
        v_hac = [
            msub(mhat(mr("γ")), mop("0")), mop(" + 2"),
            mnary("∑", [mr("k"), mop("=1")], mr("K"), [
                mdelim([mop("1 − "), mfrac(mr("k"), [mr("K"), mop(" + 1")])]), msub(mhat(mr("γ")), mr("k")),
            ]),
        ]
        return omath([
            msup(mfunc("DM"), mop("*")), mop(" = "), hln_rad, mop(" · "), stat_frac,
            mop(",   "), mhat(mr("V")), mdelim(mbar(mr("d"))), mop(" = "), *v_hac,
        ])

    if eq_num == 28:
        w_plus = mnary("∑", [mr("t"), mop("=1")], msub(mr("N"), mr("r")), [
            mfunc("𝕀"), mdelim([msub(mr("d"), mr("t")), mop(" > 0")]), mop(" · "), msub(mr("R"), mr("t")),
        ])
        def _mu_w():
            return mfrac([msub(mr("N"), mr("r")), mdelim([msub(mr("N"), mr("r")), mop(" + 1")])], mop("4"))
        return omath([
            msup(mr("W"), mop("+")), mop(" = "), w_plus,
            mop(",   "), mr("z"), mop(" = "),
            mfrac([msup(mr("W"), mop("+")), mop(" − "), _mu_w(), mop(" − 0.5 "), mfunc("sgn"), mdelim([msup(mr("W"), mop("+")), mop(" − "), _mu_w()])], msub(mr("σ"), mr("W"))),
        ])

    if eq_num == 29:
        return omath([
            msubsup(mr("p"), mdelim(mr("i")), mfunc("adj")), mop(" = "),
            mfunc("min"), mdelim([mop("1, "), mfunc("max"), msub(mop(""), [mr("j"), mop(" ≤ "), mr("i")]), mdelim([mdelim([mr("M"), mop(" − "), mr("j"), mop(" + 1")]), msub(mr("p"), mdelim(mr("j")))])]),
            mop(",   "), mr("M"), mop(" = 13"),
        ])

    raise ValueError(f"Unsupported equation number: {eq_num}")


# ---------------------------------------------------------------------------
# Inline Math Rich-Run Formatter (eliminates raw '_' and '^' in prose/tables)
# ---------------------------------------------------------------------------

_INLINE_TOKEN_RE = re.compile(
    r"(?<!\w)(?:"
    r"ℝ\^\{[^}]+\}|ℝ³⁶|10⁻⁴|m³/s|σ²|ȳ|d̄|"
    r"10\^(?:\{[^}]+\}|[0-9+-]+)|"
    r"[A-Za-zα-ωΑ-ΩΔŷ][A-Za-z0-9α-ωΑ-Ω]*(?:_\{[^}]+\}|_[A-Za-z0-9,−+-]+|\^\{[^}]+\}|\^[A-Za-z0-9*]+)+"
    r")(?!\w)"
)

_SKIP_PREFIXES = (
    "http", "doi", "HydroRAG_", "Figure_", "Table_", "S1_", "PLOS_",
    "daily_", "Applied_", "EMDAT_", "Neural_", "p_value", "SCEN_",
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

    m = re.match(r"^([^_^]+)((?:_\{[^}]+\}|_[A-Za-z0-9,−+-]+|\^\{[^}]+\}|\^[A-Za-z0-9*]+)+)$", token)
    if not m:
        _emit_run(p, _normalize_hat_char(token), font_name, font_size, bold=bold, italic=italic, color_rgb=color_rgb)
        return

    base, mods = m.group(1), m.group(2)
    base_is_upright = base.isdigit() or base in {"ℝ", "NSE", "RMSE", "MAE", "KGE", "DM", "S", "L"} or (base.startswith("Δ") and len(base) > 2)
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
        if is_sup and "_" in val:
            val = re.sub(r"_([A-Za-z0-9]+)", r"\1", val)
        _emit_run(
            p,
            _normalize_hat_char(val),
            font_name,
            font_size,
            bold=bold,
            italic=False if (val.isdigit() or val in {"Holm", "test", "Full", "Variant", "pub", "T", "*", "precip", "peak", "total", "Huber", "eff", "ACI", "cal"}) else True,
            color_rgb=color_rgb,
            sub=is_sub,
            sup=is_sup,
        )


def add_rich_math_runs(p, text, font_name="Times New Roman", font_size=12.0, bold=False, italic=False, color_rgb=None):
    """Append runs to paragraph `p`, formatting inline math terms with true subscripts/superscripts."""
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

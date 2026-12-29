"""
Stage 3: Pure OpenType Compiler (Ductus.ttf + Ductus.woff2).

Compiles the distilled handwriting kernel (`weights/handwriting_kernel.npz`) into a
100% standard OpenType Variable Font (zero JS, zero WASM, zero SVG) containing:
  - fvar: single "SEED" axis [0..32767] (default=16384, full [-1.0, +1.0] F2DOT14 range)
  - GDEF 1.3: GlyphClassDef + ItemVariationStore (KAN-derived variable GPOS advance tracking)
  - gvar: 64-knot symmetric KAN 1st-order B-Spline layer continuously deforming every atomic
          stroke's 36-point smooth quadratic Bezier outline along SEED
  - GSUB 1.1:
      * FeatureVariations (`rvrn`): 256 SEED bins injecting initial (hA_0, hB_0) states
      * `ccmp`: 6 bidirectional Discrete Flow Matching steps (18 factorized lookup passes)
                + LigatureSubst readout [char, hA, hB] -> char_variant
                + MultipleSubst atomic stroke expansion char_variant -> [s_1, ..., adv_carrier]
  - GPOS:
      * `kern`: SinglePos with VariationIndex (GDEF VarStore) deriving advance-width deltas
                directly from each variant's trained `kan_deltas` stroke-extent shifts
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import newTable
from fontTools.ttLib.tables import otTables as ot
from fontTools.ttLib.tables._f_v_a_r import Axis
from fontTools.ttLib.tables._g_v_a_r import TupleVariation
from fontTools.varLib.builder import (
    buildVarData,
    buildVarRegionList,
    buildVarStore,
)

from src.compiler.stroke_outline import build_tt_stroke_glyph, compute_ribbon_points
from src.models.stroke_codebook import symmetric_tent_specs


def _make_empty_glyph():
    return TTGlyphPen(None).glyph()


def _build_single_subst(mapping: Dict[str, str]):
    st = ot.SingleSubst()
    st.mapping = dict(mapping)
    return st


def _build_multiple_subst(mapping: Dict[str, List[str]]):
    st = ot.MultipleSubst()
    st.mapping = dict(mapping)
    return st


def _build_ligature_subst(ligatures_by_first: Dict[str, list]):
    st = ot.LigatureSubst()
    st.ligatures = {}
    for first, entries in ligatures_by_first.items():
        lig_list = []
        for components, target in entries:
            lig = ot.Ligature()
            lig.Component = list(components)
            lig.LigGlyph = target
            lig_list.append(lig)
        st.ligatures[first] = lig_list
    return st


def _build_chain_context_format3(backtrack_list, input_list, lookahead_list, seq_lookup_idx, gid_map=None):
    key_fn = (lambda g: gid_map[g]) if gid_map is not None else None
    st = ot.ChainContextSubst()
    st.Format = 3
    st.BacktrackCoverage = []
    for glyphs in backtrack_list:
        cov = ot.Coverage()
        cov.glyphs = sorted(glyphs, key=key_fn)
        st.BacktrackCoverage.append(cov)
    st.InputCoverage = []
    for glyphs in input_list:
        cov = ot.Coverage()
        cov.glyphs = sorted(glyphs, key=key_fn)
        st.InputCoverage.append(cov)
    st.LookAheadCoverage = []
    for glyphs in lookahead_list:
        cov = ot.Coverage()
        cov.glyphs = sorted(glyphs, key=key_fn)
        st.LookAheadCoverage.append(cov)
    rec = ot.SubstLookupRecord()
    rec.SequenceIndex = 0
    rec.LookupListIndex = seq_lookup_idx
    st.SubstLookupRecord = [rec]
    return st


def _make_lookup(lookup_type: int, subtables: list, flag: int = 0, use_extension: bool = True):
    lk = ot.Lookup()
    lk.LookupFlag = flag
    if use_extension:
        lk.LookupType = 7  # ExtensionSubst
        ext_subtables = []
        for st in subtables:
            ext = ot.ExtensionSubst()
            ext.Format = 1
            ext.ExtensionLookupType = lookup_type
            ext.ExtSubTable = st
            ext_subtables.append(ext)
        lk.SubTable = ext_subtables
    else:
        lk.LookupType = lookup_type
        lk.SubTable = subtables
    lk.SubTableCount = len(lk.SubTable)
    return lk


def compile_handwriting_font(
    kernel_npz: str | Path,
    out_ttf: str | Path,
    out_woff2: str | Path | None = None,
    family_name: str = "Ductus",
) -> Dict[str, object]:
    t0 = time.perf_counter()
    k = np.load(str(kernel_npz), allow_pickle=True)

    alphabet = [str(c) for c in k["alphabet"]]
    cb_coords = k["cb_coords"]              # (C, 16, 2)
    cb_speeds = k["cb_speeds"]              # (C, 16)
    kan_deltas = k["kan_deltas"]            # (C, K_knots, 16, 2)
    char_var_recipe = k["char_var_recipe"]  # (V, M_var, 3)
    char_var_adv = k["char_var_adv"]        # (V, M_var)
    init_A = k["init_A"]                    # (B_seed, V)
    init_B = k["init_B"]                    # (B_seed, V)
    flow_AL = k["flow_AL"]                  # (T, S_A, S_A)
    flow_AR = k["flow_AR"]                  # (T, S_A, S_A)
    flow_BL = k["flow_BL"]                  # (T, S_B, S_B)
    readout = k["readout"]                  # (V, S_A, S_B)

    num_seed_bins, vocab_size = init_A.shape
    num_steps, num_states_a, _ = flow_AL.shape
    num_states_b = flow_BL.shape[1]
    num_variants = char_var_recipe.shape[1]
    num_strokes, num_kan_knots, _, _ = kan_deltas.shape

    # Valid characters (skip index 0 = <UNK>)
    valid_cids = [cid for cid in range(1, vocab_size) if len(alphabet[cid]) == 1 and char_var_recipe[cid, 0, 0] >= 0]

    # 1. Glyph Inventory
    char_glyphs = [f"c_{cid:02d}" for cid in valid_cids]
    cid_to_glyph = {cid: f"c_{cid:02d}" for cid in valid_cids}
    hA_glyphs = [f"hA_{i:02d}" for i in range(num_states_a)]
    hB_glyphs = [f"hB_{i:02d}" for i in range(num_states_b)]
    variant_glyphs = [f"v_{cid:02d}_{v}" for cid in valid_cids for v in range(num_variants)]
    adv_glyphs = [f"adv_{cid:02d}_{v}" for cid in valid_cids for v in range(num_variants)]
    stroke_glyphs = [f"s_{i:03d}" for i in range(num_strokes)]

    glyph_order = (
        [".notdef", "space"]
        + char_glyphs
        + hA_glyphs
        + hB_glyphs
        + variant_glyphs
        + adv_glyphs
        + stroke_glyphs
    )

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(glyph_order)

    cmap = {ord(" "): "space"}
    for cid in valid_cids:
        cmap[ord(alphabet[cid])] = cid_to_glyph[cid]
    fb.setupCharacterMap(cmap)

    # 2. Build TrueType outlines (`glyf`) + `hmtx` + `gvar` KAN B-spline deltas
    glyf_dict = {".notdef": _make_empty_glyph(), "space": _make_empty_glyph()}
    metrics = {".notdef": (500, 0), "space": (310, 0)}

    for g in char_glyphs + hA_glyphs + hB_glyphs + variant_glyphs:
        glyf_dict[g] = _make_empty_glyph()
        metrics[g] = (0, 0)

    # Use the exact learned advance width from the trained model so real human ligature tails
    # physically reach and connect into the entry of the next character without artificial gaps!
    for cid in valid_cids:
        for v in range(num_variants):
            ag = f"adv_{cid:02d}_{v}"
            glyf_dict[ag] = _make_empty_glyph()
            learned_adv = float(char_var_adv[cid, v])
            adv = int(round(float(np.clip(learned_adv, 165.0, 820.0))))
            metrics[ag] = (adv, 0)

    tent_specs = symmetric_tent_specs(num_kan_knots)
    gvar_variations = {g: [] for g in glyph_order}

    for i, sg in enumerate(stroke_glyphs):
        base_cl = cb_coords[i]
        base_spd = cb_speeds[i]
        base_outline = compute_ribbon_points(base_cl, base_spd)
        glyph, npts = build_tt_stroke_glyph(base_outline)
        glyf_dict[sg] = glyph
        lsb = int(round(float(np.min(base_outline[:, 0]))))
        metrics[sg] = (0, lsb)

        tvs = []
        base_int = np.round(base_outline).astype(np.int32)
        for k_idx, (start, peak, end) in enumerate(tent_specs):
            def_cl = base_cl + kan_deltas[i, k_idx]
            def_outline = compute_ribbon_points(def_cl, base_spd)
            def_int = np.round(def_outline).astype(np.int32)
            diff = def_int - base_int
            deltas = [(int(dx), int(dy)) for dx, dy in diff] + [None, None, None, None]
            tvs.append(TupleVariation({"SEED": (start, peak, end)}, deltas))
        gvar_variations[sg] = tvs

    fb.setupGlyf(glyf_dict)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=850, descent=-250)
    fb.setupNameTable({
        "familyName": family_name,
        "styleName": "Regular",
        "uniqueFontIdentifier": f"{family_name}-PureOpenType-DiscreteFlow-KAN-v2",
        "version": "Version 0.2",
    })
    fb.setupOS2(sTypoAscender=850, sTypoDescender=-250, usWinAscent=850, usWinDescent=250)
    fb.setupPost()

    font = fb.font

    # 3. fvar: single SEED axis [0, 32767] with default=16384 -> full [-1.0, +1.0] F2DOT14 space (32,768 steps!)
    fvar = newTable("fvar")
    ax = Axis()
    ax.axisTag = "SEED"
    ax.minValue = 0.0
    ax.defaultValue = 16384.0
    ax.maxValue = 32767.0
    ax.flags = 0
    ax.axisNameID = font["name"].addName("Seed")
    fvar.axes = [ax]
    fvar.instances = []
    font["fvar"] = fvar

    # 4. gvar
    gvar = newTable("gvar")
    gvar.variations = gvar_variations
    font["gvar"] = gvar

    # 5. GDEF 1.3: GlyphClassDef + VarStore (for SEED-coupled GPOS micro-rhythm across [-1,+1])
    gdef = newTable("GDEF")
    gdef_t = ot.GDEF()
    gdef_t.Version = 0x00010003
    gcd = ot.GlyphClassDef()
    gcd.classDefs = {}
    for g in char_glyphs + variant_glyphs + adv_glyphs + stroke_glyphs:
        gcd.classDefs[g] = 1  # Base
    for g in hA_glyphs + hB_glyphs:
        gcd.classDefs[g] = 3  # Mark (carrier glyphs ignored by Base ops, visible to IgnoreBaseGlyphs!)
    gdef_t.GlyphClassDef = gcd
    gdef_t.AttachList = None
    gdef_t.LigCaretList = None
    gdef_t.MarkAttachClassDef = None
    gdef_t.MarkGlyphSetsDef = None

    regions = [{"SEED": (start, peak, end)} for (start, peak, end) in tent_specs]
    region_list = buildVarRegionList(regions, ["SEED"])

    # Derive each adv_<cid>_<v>'s horizontal advance delta across all 64 KAN knots
    # directly from its constituent strokes' trained `kan_deltas` horizontal extent shift,
    # keeping inter-character spacing & ligature contact points aligned with `gvar` deformation.
    delta_items = []
    for cid in valid_cids:
        for v in range(num_variants):
            recipe = [int(sid) for sid in char_var_recipe[cid, v] if int(sid) >= 0]
            if not recipe:
                recipe = [0]
            base_adv = float(metrics[f"adv_{cid:02d}_{v}"][0])
            base_max_x = max(float(np.max(cb_coords[sid, :, 0])) for sid in recipe)
            knot_deltas = []
            for k_idx in range(num_kan_knots):
                def_max_x = max(
                    float(np.max(cb_coords[sid, :, 0] + kan_deltas[sid, k_idx, :, 0]))
                    for sid in recipe
                )
                raw_dx = float(np.clip(def_max_x - base_max_x, -60.0, 60.0))
                # Never shrink effective advance below 120 UPM
                clamped_dx = max(raw_dx, 120.0 - base_adv)
                knot_deltas.append(int(round(clamped_dx)))
            delta_items.append(knot_deltas)
    var_data = buildVarData(list(range(num_kan_knots)), delta_items)
    gdef_t.VarStore = buildVarStore(region_list, [var_data])
    gdef.table = gdef_t
    font["GDEF"] = gdef

    # 6. GSUB 1.1: FeatureVariations (rvrn) + 6-step Bidirectional Discrete Flow Matching (ccmp)
    lookups = []

    # 6a. 32 SEED-bin init lookups: char -> [char, hA_0, hB_0]
    seed_init_lookup_indices = []
    for b in range(num_seed_bins):
        mapping = {}
        for cid in valid_cids:
            cg = cid_to_glyph[cid]
            ha = hA_glyphs[int(init_A[b, cid])]
            hb_g = hB_glyphs[int(init_B[b, cid])]
            mapping[cg] = [cg, ha, hb_g]
        idx = len(lookups)
        lookups.append(_make_lookup(2, [_build_multiple_subst(mapping)], flag=0, use_extension=True))
        seed_init_lookup_indices.append(idx)

    # 6b. 6 Bidirectional Discrete Flow Matching steps (18 factorized passes)
    ccmp_lookup_indices = []
    total_flow_rules = 0

    for t in range(num_steps):
        # --- Head A: Left -> Center ---
        subtables_L = []
        for prev_a in range(num_states_a):
            trans = {hA_glyphs[cur_a]: hA_glyphs[int(flow_AL[t, prev_a, cur_a])] for cur_a in range(num_states_a)}
            total_flow_rules += num_states_a
            nested_idx = len(lookups)
            lookups.append(_make_lookup(1, [_build_single_subst(trans)], flag=0x0002, use_extension=True))
            subtables_L.append(
                _build_chain_context_format3(
                    backtrack_list=[hB_glyphs, [hA_glyphs[prev_a]]],
                    input_list=[hA_glyphs],
                    lookahead_list=[],
                    seq_lookup_idx=nested_idx,
                )
            )
        pass_L_idx = len(lookups)
        lookups.append(_make_lookup(6, subtables_L, flag=0x0002, use_extension=True))
        ccmp_lookup_indices.append(pass_L_idx)

        # --- Head A: Right -> Center ---
        subtables_R = []
        for right_a in range(num_states_a):
            trans = {hA_glyphs[cur_a]: hA_glyphs[int(flow_AR[t, cur_a, right_a])] for cur_a in range(num_states_a)}
            total_flow_rules += num_states_a
            nested_idx = len(lookups)
            lookups.append(_make_lookup(1, [_build_single_subst(trans)], flag=0x0002, use_extension=True))
            subtables_R.append(
                _build_chain_context_format3(
                    backtrack_list=[],
                    input_list=[hA_glyphs],
                    lookahead_list=[hB_glyphs, [hA_glyphs[right_a]]],
                    seq_lookup_idx=nested_idx,
                )
            )
        pass_R_idx = len(lookups)
        lookups.append(_make_lookup(6, subtables_R, flag=0x0002, use_extension=True))
        ccmp_lookup_indices.append(pass_R_idx)

        # --- Head B: Left -> Center (rhythm / anti-repetition) ---
        subtables_BL = []
        for prev_b in range(num_states_b):
            trans = {hB_glyphs[cur_b]: hB_glyphs[int(flow_BL[t, prev_b, cur_b])] for cur_b in range(num_states_b)}
            total_flow_rules += num_states_b
            nested_idx = len(lookups)
            lookups.append(_make_lookup(1, [_build_single_subst(trans)], flag=0x0002, use_extension=True))
            subtables_BL.append(
                _build_chain_context_format3(
                    backtrack_list=[hA_glyphs, [hB_glyphs[prev_b]]],
                    input_list=[hB_glyphs],
                    lookahead_list=[],
                    seq_lookup_idx=nested_idx,
                )
            )
        pass_BL_idx = len(lookups)
        lookups.append(_make_lookup(6, subtables_BL, flag=0x0002, use_extension=True))
        ccmp_lookup_indices.append(pass_BL_idx)

    # 6c. Readout LigatureSubst: [c, hA, hB] -> v_<cid>_<v>
    ligs_by_first = {}
    readout_count = 0
    for cid in valid_cids:
        cg = cid_to_glyph[cid]
        entries = []
        for a in range(num_states_a):
            for b in range(num_states_b):
                v = int(readout[cid, a, b]) % num_variants
                entries.append(([hA_glyphs[a], hB_glyphs[b]], f"v_{cid:02d}_{v}"))
                readout_count += 1
        ligs_by_first[cg] = entries
    readout_idx = len(lookups)
    lookups.append(_make_lookup(4, [_build_ligature_subst(ligs_by_first)], flag=0, use_extension=True))
    ccmp_lookup_indices.append(readout_idx)

    # 6d. Atomic Stroke Expansion MultipleSubst: v_<cid>_<v> -> [s_1, ..., adv_<cid>_<v>]
    stroke_expand_map = {}
    for cid in valid_cids:
        for v in range(num_variants):
            recipe = [int(sid) for sid in char_var_recipe[cid, v] if int(sid) >= 0]
            if not recipe:
                recipe = [0]
            seq = [stroke_glyphs[sid] for sid in recipe] + [f"adv_{cid:02d}_{v}"]
            stroke_expand_map[f"v_{cid:02d}_{v}"] = seq
    expand_idx = len(lookups)
    lookups.append(_make_lookup(2, [_build_multiple_subst(stroke_expand_map)], flag=0, use_extension=True))
    ccmp_lookup_indices.append(expand_idx)
    gid_map = {g: idx for idx, g in enumerate(glyph_order)}

    # Assemble GSUB 1.1
    gsub = newTable("GSUB")
    gsub_t = ot.GSUB()
    gsub_t.Version = 0x00010001

    feat_ccmp = ot.FeatureRecord()
    feat_ccmp.FeatureTag = "ccmp"
    feat_ccmp.Feature = ot.Feature()
    feat_ccmp.Feature.FeatureParams = None
    feat_ccmp.Feature.LookupListIndex = ccmp_lookup_indices
    feat_ccmp.Feature.LookupCount = len(ccmp_lookup_indices)

    default_bin = num_seed_bins // 2
    feat_rvrn = ot.FeatureRecord()
    feat_rvrn.FeatureTag = "rvrn"
    feat_rvrn.Feature = ot.Feature()
    feat_rvrn.Feature.FeatureParams = None
    feat_rvrn.Feature.LookupListIndex = [seed_init_lookup_indices[default_bin]]
    feat_rvrn.Feature.LookupCount = 1

    gsub_t.FeatureList = ot.FeatureList()
    gsub_t.FeatureList.FeatureRecord = [feat_ccmp, feat_rvrn]
    gsub_t.FeatureList.FeatureCount = 2

    def _make_script(tag, feat_indices):
        sr = ot.ScriptRecord()
        sr.ScriptTag = tag
        sr.Script = ot.Script()
        sr.Script.DefaultLangSys = ot.DefaultLangSys()
        sr.Script.DefaultLangSys.LookupOrder = None
        sr.Script.DefaultLangSys.ReqFeatureIndex = 0xFFFF
        sr.Script.DefaultLangSys.FeatureIndex = list(feat_indices)
        sr.Script.DefaultLangSys.FeatureCount = len(feat_indices)
        sr.Script.LangSysRecord = []
        sr.Script.LangSysCount = 0
        return sr

    gsub_t.ScriptList = ot.ScriptList()
    gsub_t.ScriptList.ScriptRecord = [_make_script("DFLT", [0, 1]), _make_script("latn", [0, 1])]
    gsub_t.ScriptList.ScriptCount = 2
    gsub_t.LookupList = ot.LookupList()
    gsub_t.LookupList.Lookup = lookups
    gsub_t.LookupList.LookupCount = len(lookups)

    # FeatureVariations on rvrn (FeatureIndex = 1): cover full [-1.0, +1.0] across num_seed_bins
    fv = ot.FeatureVariations()
    fv.Version = 0x00010000
    fv.FeatureVariationRecord = []
    for b in range(num_seed_bins):
        if b == default_bin:
            continue
        rec = ot.FeatureVariationRecord()
        cs = ot.ConditionSet()
        cond = ot.ConditionTable()
        cond.Format = 1
        cond.AxisIndex = 0
        cond.FilterRangeMinValue = -1.0 if b == 0 else (-1.0 + 2.0 * b / num_seed_bins)
        cond.FilterRangeMaxValue = 1.0 if b == num_seed_bins - 1 else (-1.0 + 2.0 * (b + 1) / num_seed_bins)
        cs.ConditionTable = [cond]
        cs.ConditionCount = 1
        rec.ConditionSet = cs

        fts = ot.FeatureTableSubstitution()
        fts.Version = 0x00010000
        sub_rec = ot.FeatureTableSubstitutionRecord()
        sub_rec.FeatureIndex = 1  # rvrn
        alt_feat = ot.Feature()
        alt_feat.FeatureParams = None
        alt_feat.LookupListIndex = [seed_init_lookup_indices[b]]
        alt_feat.LookupCount = 1
        sub_rec.Feature = alt_feat
        fts.SubstitutionRecord = [sub_rec]
        fts.SubstitutionCount = 1
        rec.FeatureTableSubstitution = fts

        fv.FeatureVariationRecord.append(rec)
    fv.FeatureVariationCount = len(fv.FeatureVariationRecord)
    gsub_t.FeatureVariations = fv
    gsub.table = gsub_t
    font["GSUB"] = gsub

    # 7. GPOS: SinglePos with VariationIndex (GDEF VarStore) on adv_glyphs for SEED-coupled spacing
    gpos = newTable("GPOS")
    gpos_t = ot.GPOS()
    gpos_t.Version = 0x00010000

    sp = ot.SinglePos()
    sp.Format = 2
    cov = ot.Coverage()
    sorted_adv = sorted(adv_glyphs, key=lambda g: gid_map[g])
    cov.glyphs = sorted_adv
    sp.Coverage = cov
    sp.ValueFormat = 0x0040  # XAdvDevice (VariationIndex!)
    sp.Value = []
    for idx_a, _ in enumerate(sorted_adv):
        vr = ot.ValueRecord()
        dev = ot.Device()
        dev.DeltaFormat = 0x8000
        dev.StartSize = 0
        dev.EndSize = idx_a
        vr.XAdvDevice = dev
        sp.Value.append(vr)
    sp.ValueCount = len(sp.Value)

    gpos_lk = ot.Lookup()
    gpos_lk.LookupType = 1  # SinglePos
    gpos_lk.LookupFlag = 0
    gpos_lk.SubTable = [sp]
    gpos_lk.SubTableCount = 1

    gpos_feat = ot.FeatureRecord()
    gpos_feat.FeatureTag = "kern"
    gpos_feat.Feature = ot.Feature()
    gpos_feat.Feature.FeatureParams = None
    gpos_feat.Feature.LookupListIndex = [0]
    gpos_feat.Feature.LookupCount = 1

    gpos_t.FeatureList = ot.FeatureList()
    gpos_t.FeatureList.FeatureRecord = [gpos_feat]
    gpos_t.FeatureList.FeatureCount = 1
    gpos_t.ScriptList = ot.ScriptList()
    gpos_t.ScriptList.ScriptRecord = [_make_script("DFLT", [0]), _make_script("latn", [0])]
    gpos_t.ScriptList.ScriptCount = 2
    gpos_t.LookupList = ot.LookupList()
    gpos_t.LookupList.Lookup = [gpos_lk]
    gpos_t.LookupList.LookupCount = 1
    gpos.table = gpos_t
    font["GPOS"] = gpos

    # 8. Save TTF & WOFF2
    out_ttf = Path(out_ttf)
    out_ttf.parent.mkdir(parents=True, exist_ok=True)
    font.save(str(out_ttf))
    ttf_bytes = out_ttf.stat().st_size

    woff2_bytes = 0
    if out_woff2 is not None:
        out_woff2 = Path(out_woff2)
        out_woff2.parent.mkdir(parents=True, exist_ok=True)
        font.flavor = "woff2"
        font.save(str(out_woff2))
        woff2_bytes = out_woff2.stat().st_size

    dt = time.perf_counter() - t0
    stats = {
        "build_sec": round(dt, 2),
        "glyphs": len(glyph_order),
        "valid_chars": len(valid_cids),
        "atomic_strokes": num_strokes,
        "gsub_lookups": len(lookups),
        "flow_rules": total_flow_rules,
        "readout_rules": readout_count,
        "ttf_bytes": ttf_bytes,
        "woff2_bytes": woff2_bytes,
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description="Compile Ductus OpenType font from kernel .npz")
    parser.add_argument("--kernel", required=True, help="Path to handwriting_kernel.npz")
    parser.add_argument("--out-ttf", default="dist/Ductus.ttf")
    parser.add_argument("--out-woff2", default="dist/Ductus.woff2")
    args = parser.parse_args()
    stats = compile_handwriting_font(args.kernel, args.out_ttf, args.out_woff2)
    print("Compiled Ductus:", stats)


if __name__ == "__main__":
    main()

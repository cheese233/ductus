# Ductus — Pure OpenType Neural Handwriting Font

**Ductus** *(Latin: the kinetic order, direction, and commanding flow of pen strokes)* is a pure OpenType Variable Font (`Ductus.ttf` / `Ductus.woff2`) that runs a trained **6-step Bidirectional Discrete Flow Matching + 64-knot Symmetric KAN B-Spline** neural network natively inside mainstream browser text engines (Chrome, Safari, Firefox, Edge) — with **zero JavaScript, zero WebAssembly, and zero SVG**.

Pass any seed via CSS `font-variation-settings: "SEED" 16384;` (`SEED ∈ [0..32767]`, full 32,768-step `F2DOT14` precision) and the font dynamically synthesizes semi-cursive English handwriting **stroke-by-stroke** from a legibility-verified atomic stroke codebook trained directly on real human pen-down trajectories.

## Architecture

1. **Stage 1 — Writing Process Teacher (`src/models/dit_flow.py`)**
   - 22.5M-parameter 1D Diffusion Transformer (**DiT**, RoPE + AdaLN-Zero) trained for 55 epochs with **Rectified Flow Matching** on the character-aligned **DeepWriting** online handwriting dataset (294 writers, 34,255 sequences, full 69-char English ASCII), preserving real human pen-down inter-character ligatures.
2. **Stage 1.2 & 1.5 — Post-Training Legibility Critic (`src/models/legibility_critic.py`)**
   - 70-class stroke legibility reward model (93.14% val accuracy) performing Best-of-2 rejection sampling across 256 smooth writer-style `SEED` anchors and Post-Quantization Critic Repair to eliminate character confusion.
3. **Stage 2 — Atomic Stroke Codebook + Discrete Flow Student (`src/models/stroke_codebook.py`, `src/models/discrete_flow.py`)**
   - **Atomic Stroke Codebook**: 1,103 legibility-verified atomic strokes with velocity-coupled dynamic nib widths and **64-knot symmetric KAN (1st-order B-Spline) `gvar` deltas** covering `[-1.0, +1.0]`.
   - **6-Step Bidirectional Discrete Flow Matching Student**: OpenType-isomorphic 2-head factorized discrete flow network (`hA` 32 states × `hB` 16 states = 512 joint states, 18 factorized `Left→Center` / `Right→Center` passes, ±6 character receptive field, 256 `SEED` bins, 12 variants per character).
4. **Stage 3 — Pure OpenType Compiler (`src/compiler/build_font.py`)**
   - Compiles weights losslessly into `fvar`, `gvar` (64-knot KAN splines), `GDEF 1.3` (`ItemVariationStore`), `GSUB 1.1` (`FeatureVariations` on `rvrn` + `ccmp` flow passes + `LigatureSubst` readout + `MultipleSubst` atomic stroke expansion), and `GPOS` (`SinglePos` `VariationIndex`).
   - Passes **OpenType Sanitizer (OTS 9.2.0)** and runs natively in **HarfBuzz** (~1,900 sentences/sec) and **CoreText**.

## Quickstart

```bash
# 1. Train Teacher, Post-Train Critic & Distill Student (on GPU / Colab)
python -m src.train.train_pipeline --out-kernel weights/handwriting_kernel.npz

# 2. Compile Pure OpenType Font (dist/Ductus.ttf + dist/Ductus.woff2)
python -m src.compiler.build_font --kernel weights/handwriting_kernel.npz \
  --out-ttf dist/Ductus.ttf --out-woff2 dist/Ductus.woff2

# 3. Run OTS Audit, HarfBuzz Parity Check & Render Specimen Sheet
python -m src.verify.audit_font --ttf dist/Ductus.ttf --woff2 dist/Ductus.woff2 \
  --specimen artifacts/specimen.png

# 4. Open Zero-JS Interactive Demo
open demo/index.html
```

## License

Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`). See [`LICENSE`](LICENSE) for full terms.

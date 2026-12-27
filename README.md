# FlowStroke — Pure OpenType Neural Handwriting Font

**FlowStroke** is a pure OpenType Variable Font (`.ttf` / `.woff2`) that runs a trained **6-step Bidirectional Discrete Flow Matching + 12-knot KAN B-Spline** neural network natively inside mainstream browser text engines (Chrome, Safari, Firefox, Edge) — with **zero JavaScript, zero WebAssembly, and zero SVG**.

Pass any seed via CSS `font-variation-settings: "SEED" 420;` and the font dynamically synthesizes semi-cursive English handwriting **stroke-by-stroke** from a learned atomic stroke codebook.

## Architecture

1. **Stage 1 — Writing Process Teacher (`src/models/dit_flow.py`)**
   - 1D Diffusion Transformer (**DiT**, RoPE + AdaLN-Zero) trained with **Rectified Flow Matching** on the character-aligned **DeepWriting** online handwriting dataset (294 writers, full English ASCII).
   - Learns realistic human stroke trajectories, velocity-coupled pen dynamics, and bidirectional semi-cursive flow.
2. **Stage 2 — Atomic Stroke Codebook + Discrete Flow Distillation (`src/models/stroke_codebook.py`, `src/models/discrete_flow.py`)**
   - **Atomic Stroke Codebook**: Distills Teacher trajectories into 384 shared canonical strokes with velocity-coupled dynamic nib widths and **12-knot KAN (1st-order B-Spline) `gvar` deltas** fitted via ridge regression along `SEED`.
   - **6-Step Bidirectional Discrete Flow Matching Student**: OpenType-isomorphic 2-head factorized discrete flow network (`hA` 32 states × `hB` 16 states = 512 joint states, 18 factorized `Left→Center` / `Right→Center` passes, ±6 character receptive field), trained via Straight-Through Gumbel-Softmax with anti-repetition diversity loss.
3. **Stage 3 — Pure OpenType Compiler (`src/compiler/build_font.py`)**
   - Compiles the distilled weights losslessly into standard OpenType tables: `fvar`, `gvar` (KAN splines), `GDEF 1.3` (`ItemVariationStore`), `GSUB 1.1` (`FeatureVariations` on `rvrn` + `ccmp` flow passes + `LigatureSubst` readout + `MultipleSubst` atomic stroke expansion), and `GPOS` (`SinglePos` `VariationIndex`).
   - Passes **OpenType Sanitizer (OTS 9.2.0)** and runs natively in **HarfBuzz** and **CoreText**.

## Quickstart

```bash
# 1. Train Teacher & Distill Student (on GPU / Colab L4)
python -m src.train.train_pipeline --out-kernel weights/handwriting_kernel.npz

# 2. Compile Pure OpenType Font (.ttf + .woff2)
python -m src.compiler.build_font --kernel weights/handwriting_kernel.npz \
  --out-ttf dist/FlowStroke.ttf --out-woff2 dist/FlowStroke.woff2

# 3. Run OTS Audit, HarfBuzz Parity Check & Render Specimen Sheet
python -m src.verify.audit_font --ttf dist/FlowStroke.ttf --woff2 dist/FlowStroke.woff2 \
  --specimen artifacts/specimen.png

# 4. Open Zero-JS Interactive Demo
open demo/index.html
```

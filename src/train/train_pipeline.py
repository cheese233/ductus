"""
End-to-End Colab L4 Training & Distillation Pipeline for FlowStroke:
  1. Preprocess DeepWriting character-aligned multi-stroke dataset
  2. Train Stage 1 Teacher: 1D DiT + Rectified Flow Matching (bf16, EMA)
  3. Generate Teacher-distilled contextual stroke corpus across 32 smooth SEED style anchors
  4. Fit Stage 2A: Atomic Stroke Codebook (C=384) + Exact OpenType gvar KAN 12-knot B-Spline deltas
  5. Train Stage 2B: 6-step Bidirectional Discrete Flow Matching Student (Gumbel-Softmax STE)
  6. Export lossless discrete tables + stroke codebook to `weights/handwriting_kernel.npz`
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.data.deepwriting import CHAR_DIM, preprocess_deepwriting_npz
from src.models.discrete_flow import DiscreteFlowStudent
from src.models.dit_flow import HandwritingDiT
from src.models.stroke_codebook import NUM_KAN_KNOTS, build_stroke_codebook_and_recipes


def build_smooth_seed_manifold(writer_weights: np.ndarray, num_seed_bins: int = 32) -> np.ndarray:
    """
    Construct a smooth 1D trajectory of `num_seed_bins` style vectors z(s) through
    the Teacher's learned writer embedding space using top PCA components so sliding
    SEED continuously explores real human handwriting styles without abrupt jumps.
    """
    W = writer_weights.astype(np.float64)
    mean_w = W.mean(axis=0, keepdims=True)
    Xc = W - mean_w
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    # Use top 4 principal style directions along a smooth Lissajous-like curve
    std_pcs = S[:4] / math.sqrt(max(len(W) - 1, 1))
    pcs = Vt[:4]  # (4, style_dim)

    t = np.linspace(0.0, 1.0, num_seed_bins, endpoint=False)
    # Smooth multi-frequency curve covering the writer manifold
    c0 = 1.35 * np.cos(2.0 * np.pi * t)
    c1 = 1.35 * np.sin(2.0 * np.pi * t)
    c2 = 0.90 * np.cos(4.0 * np.pi * t + 0.5)
    c3 = 0.70 * np.sin(6.0 * np.pi * t + 1.1)
    coeffs = np.stack([c0, c1, c2, c3], axis=-1) * std_pcs[None, :]  # (B, 4)
    z = mean_w + coeffs @ pcs
    return z.astype(np.float32)


def train_teacher(
    data: Dict[str, np.ndarray],
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 3e-4,
    ckpt_path: Path = Path("checkpoints/dit_teacher.pt"),
) -> HandwritingDiT:
    print(f"\n[Stage 1] Training 1D DiT + Rectified Flow Matching Teacher on {device}...")
    char_ids = torch.from_numpy(data["char_ids"]).long()
    char_vecs = torch.from_numpy(data["char_vecs"]).float()
    char_mask = torch.from_numpy(data["char_mask"]).bool()
    writer_ids = torch.from_numpy(data["writer_ids"]).long()

    ds = TensorDataset(char_ids, char_vecs, char_mask, writer_ids)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)

    vocab_size = len(data["alphabet"])
    num_writers = int(data["num_writers"])
    model = HandwritingDiT(
        vocab_size=vocab_size,
        num_writers=num_writers,
        char_dim=CHAR_DIM,
        d_model=384,
        n_heads=6,
        depth=8,
        style_dim=64,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  DiT Teacher params: {n_params/1e6:.2f}M | Train seqs: {len(ds)} | Epochs: {epochs}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.95))
    total_steps = epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=1e-5)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    t0 = time.perf_counter()
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for b_cid, b_vec, b_msk, b_wid in loader:
            b_cid = b_cid.to(device, non_blocking=True)
            b_vec = b_vec.to(device, non_blocking=True)
            b_msk = b_msk.to(device, non_blocking=True)
            b_wid = b_wid.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = model.compute_flow_loss(b_vec, b_cid, b_wid, b_msk)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            # EMA update
            with torch.no_grad():
                decay = min(0.995, (1 + step) / (10 + step))
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

            ep_loss += float(loss.item())
            step += 1

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            elapsed = time.perf_counter() - t0
            print(f"  Epoch {ep:02d}/{epochs} | flow_loss={ep_loss/len(loader):.4f} | elapsed={elapsed:.1f}s")

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "ema_state": ema_model.state_dict(),
        "vocab_size": vocab_size,
        "num_writers": num_writers,
        "alphabet": data["alphabet"],
    }, str(ckpt_path))
    print(f"  Saved Teacher checkpoint -> {ckpt_path}")
    return ema_model


@torch.no_grad()
def synthesize_distillation_corpus(
    teacher: HandwritingDiT,
    data: Dict[str, np.ndarray],
    device: torch.device,
    num_seed_bins: int = 32,
    seqs_per_seed: int = 320,
    ode_steps: int = 20,
) -> Dict[str, np.ndarray]:
    """
    Use the trained DiT Flow Matching Teacher to generate a rich, character-aligned
    synthetic handwriting corpus across all 32 smooth SEED style anchors, ensuring
    every single ASCII character is well-covered in realistic word contexts.
    """
    print(f"\n[Stage 1.5] Synthesizing Teacher distillation corpus ({num_seed_bins} seeds x {seqs_per_seed} seqs)...")
    teacher.eval()
    writer_w = teacher.writer_emb.weight.detach().cpu().numpy()
    seed_styles = build_smooth_seed_manifold(writer_w, num_seed_bins=num_seed_bins)  # (32, 64)

    real_cids = data["char_ids"]
    real_masks = data["char_mask"]
    vocab_size = len(data["alphabet"])
    L = real_cids.shape[1]
    rng = np.random.default_rng(2026)

    # Guarantee coverage of rare chars (digits, punctuation, rare capitals) by adding structured prompts
    all_valid_cids = list(range(1, vocab_size))
    extra_cids = []
    extra_masks = []
    for _ in range(256):
        seq = rng.choice(all_valid_cids, size=L, replace=True).astype(np.int32)
        extra_cids.append(seq)
        extra_masks.append(np.ones(L, dtype=bool))
    pool_cids = np.concatenate([real_cids, np.stack(extra_cids)], axis=0)
    pool_masks = np.concatenate([real_masks, np.stack(extra_masks)], axis=0)

    out_cids = []
    out_masks = []
    out_vecs = []
    out_seed_bins = []

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = device.type == "cuda"

    t0 = time.perf_counter()
    batch_sz = 128
    for sb in range(num_seed_bins):
        # Sample sequences for this seed bin
        idxs = rng.choice(len(pool_cids), size=seqs_per_seed, replace=False)
        cids_sb = pool_cids[idxs]
        masks_sb = pool_masks[idxs]
        z_sb = torch.from_numpy(seed_styles[sb]).to(device)  # (64,)

        vecs_chunks = []
        for start in range(0, seqs_per_seed, batch_sz):
            end = min(start + batch_sz, seqs_per_seed)
            b_cid = torch.from_numpy(cids_sb[start:end]).long().to(device)
            b_msk = torch.from_numpy(masks_sb[start:end]).bool().to(device)
            b_z = z_sb.unsqueeze(0).expand(end - start, -1)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                gen = teacher.sample(b_cid, b_z, valid_mask=b_msk, steps=ode_steps, guidance_scale=1.4)
            vecs_chunks.append(gen.float().cpu().numpy())

        out_cids.append(cids_sb)
        out_masks.append(masks_sb)
        out_vecs.append(np.concatenate(vecs_chunks, axis=0))
        out_seed_bins.append(np.full(seqs_per_seed, sb, dtype=np.int32))

        if (sb + 1) % 8 == 0 or sb == num_seed_bins - 1:
            print(f"  Generated {sb + 1}/{num_seed_bins} seed bins ({time.perf_counter() - t0:.1f}s)")

    return {
        "char_ids": np.concatenate(out_cids, axis=0),
        "char_mask": np.concatenate(out_masks, axis=0),
        "char_vecs": np.concatenate(out_vecs, axis=0),
        "seed_bins": np.concatenate(out_seed_bins, axis=0),
    }


def train_discrete_flow_student(
    synth: Dict[str, np.ndarray],
    target_variants: np.ndarray,
    vocab_size: int,
    device: torch.device,
    num_seed_bins: int = 32,
    num_states_a: int = 32,
    num_states_b: int = 16,
    num_steps: int = 6,
    num_variants: int = 8,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 3e-2,
) -> Tuple[DiscreteFlowStudent, float]:
    print(f"\n[Stage 2B] Training 6-Step Bidirectional Discrete Flow Matching Student on {device}...")
    cids = torch.from_numpy(synth["char_ids"]).long()
    masks = torch.from_numpy(synth["char_mask"]).bool()
    sbins = torch.from_numpy(synth["seed_bins"]).long()
    targets = torch.from_numpy(target_variants).long()  # [N, L]

    ds = TensorDataset(cids, masks, sbins, targets)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    student = DiscreteFlowStudent(
        vocab_size=vocab_size,
        num_seed_bins=num_seed_bins,
        num_states_a=num_states_a,
        num_states_b=num_states_b,
        num_steps=num_steps,
        num_variants=num_variants,
    ).to(device)

    opt = torch.optim.Adam(student.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * len(loader), 1), eta_min=2e-3)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        student.train()
        # Anneal Gumbel-Softmax temperature from 2.0 -> 0.2
        frac = (ep - 1) / max(epochs - 1, 1)
        tau = 2.0 * (0.1 ** frac)
        ep_loss = 0.0

        for b_cid, b_msk, b_sb, b_tgt in loader:
            b_cid = b_cid.to(device)
            b_msk = b_msk.to(device)
            b_sb = b_sb.to(device)
            b_tgt = b_tgt.to(device)

            opt.zero_grad(set_to_none=True)
            logits = student(b_cid, b_sb, b_msk, tau=tau)  # [B, L, V]

            # Masked cross-entropy against Teacher variant clusters
            ce = F.cross_entropy(logits[b_msk], b_tgt[b_msk])

            # Anti-repetition diversity loss: when adjacent letters are identical (e.g. 'll', 'ee'),
            # encourage distinct stroke variant distributions!
            same_adj = (b_cid[:, 1:] == b_cid[:, :-1]) & b_msk[:, 1:] & b_msk[:, :-1]
            if same_adj.any():
                p_prev = F.softmax(logits[:, :-1], dim=-1)
                p_curr = F.softmax(logits[:, 1:], dim=-1)
                overlap = (p_prev * p_curr).sum(dim=-1)  # prob of identical variant
                div_loss = overlap[same_adj].mean()
            else:
                div_loss = torch.tensor(0.0, device=device)

            loss = ce + 0.15 * div_loss
            loss.backward()
            opt.step()
            scheduler.step()
            ep_loss += float(loss.item())

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            # Evaluate hard argmax accuracy (exact OpenType parity!)
            student.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for b_cid, b_msk, b_sb, b_tgt in loader:
                    b_cid, b_msk, b_sb, b_tgt = b_cid.to(device), b_msk.to(device), b_sb.to(device), b_tgt.to(device)
                    pred = student(b_cid, b_sb, b_msk, tau=0.1).argmax(dim=-1)
                    correct += int((pred[b_msk] == b_tgt[b_msk]).sum().item())
                    total += int(b_msk.sum().item())
            acc = correct / max(total, 1)
            print(f"  Epoch {ep:02d}/{epochs} | tau={tau:.2f} | loss={ep_loss/len(loader):.4f} | hard_argmax_acc={acc*100:.2f}% | elapsed={time.perf_counter()-t0:.1f}s")

    return student, acc


def main():
    parser = argparse.ArgumentParser(description="End-to-end FlowStroke training & distillation pipeline")
    parser.add_argument("--data-npz", default="data/deepwriting/deepwriting_training.npz")
    parser.add_argument("--out-kernel", default="weights/handwriting_kernel.npz")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit training samples (for quick smoke test)")
    parser.add_argument("--teacher-epochs", type=int, default=35)
    parser.add_argument("--student-epochs", type=int, default=30)
    parser.add_argument("--seqs-per-seed", type=int, default=320)
    parser.add_argument("--codebook-size", type=int, default=512)
    parser.add_argument("--ode-steps", type=int, default=20)
    parser.add_argument("--resume-teacher", default=None, help="Path to existing dit_teacher.pt to skip Stage 1")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== FlowStroke Pipeline | device={device} ===")

    # 0. Auto-download DeepWriting if missing (e.g. fresh Colab L4 VM)
    data_path = Path(args.data_npz)
    if not data_path.exists():
        import urllib.request, zipfile
        zip_path = Path("data/deepwriting_dataset.zip")
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading DeepWriting dataset (49.9 MB)...")
        urllib.request.urlretrieve(
            "https://files.ait.ethz.ch/projects/deepwriting/deepwriting_dataset.zip",
            str(zip_path),
        )
        with zipfile.ZipFile(str(zip_path), "r") as zf:
            zf.extractall("data/deepwriting")
        print("Extracted DeepWriting dataset.")

    # 1. Preprocess DeepWriting
    t0 = time.perf_counter()
    data = preprocess_deepwriting_npz(args.data_npz, max_seq_len=16, max_samples=args.max_samples)
    print(f"Loaded DeepWriting: {data['char_ids'].shape[0]} sequences, {len(data['alphabet'])} vocab, {int(data['num_writers'])} writers ({time.perf_counter()-t0:.1f}s)")

    # 2. Train or resume Stage 1 DiT + Flow Matching Teacher
    if args.resume_teacher and Path(args.resume_teacher).exists():
        ckpt = torch.load(args.resume_teacher, map_location=device, weights_only=False)
        teacher = HandwritingDiT(
            vocab_size=int(ckpt["vocab_size"]),
            num_writers=int(ckpt["num_writers"]),
            char_dim=CHAR_DIM,
            d_model=384,
            n_heads=6,
            depth=8,
            style_dim=64,
        ).to(device)
        teacher.load_state_dict(ckpt["ema_state"])
        teacher.eval()
        print(f"Resumed trained Teacher from {args.resume_teacher}")
    else:
        teacher = train_teacher(data, device=device, epochs=args.teacher_epochs)

    # 3. Synthesize Teacher distillation corpus across 32 smooth SEED style anchors
    synth = synthesize_distillation_corpus(
        teacher, data, device=device, num_seed_bins=32, seqs_per_seed=args.seqs_per_seed, ode_steps=args.ode_steps
    )

    # 4. Stage 2A: Atomic Stroke Codebook + KAN 12-knot gvar B-Spline fitting
    print("\n[Stage 2A] Building Atomic Stroke Codebook & fitting KAN gvar B-Spline deltas...")
    N, L = synth["char_ids"].shape
    mask_flat = synth["char_mask"].reshape(-1)
    cids_flat = synth["char_ids"].reshape(-1)[mask_flat]
    vecs_flat = synth["char_vecs"].reshape(-1, CHAR_DIM)[mask_flat]
    sbins_flat = np.repeat(synth["seed_bins"], L)[mask_flat]

    cb = build_stroke_codebook_and_recipes(
        char_ids_flat=cids_flat,
        char_vecs_flat=vecs_flat,
        seed_bins_flat=sbins_flat,
        alphabet=data["alphabet"],
        num_variants=8,
        codebook_size=args.codebook_size,
        num_seed_bins=32,
        num_kan_knots=NUM_KAN_KNOTS,
    )
    # Reconstruct [N, L] target variant grid
    target_variants_flat = np.zeros(N * L, dtype=np.int32)
    target_variants_flat[mask_flat] = cb["sample_variant_labels"]
    target_variants = target_variants_flat.reshape(N, L)
    print(f"  Codebook built: {cb['cb_coords'].shape[0]} atomic strokes, KAN deltas {cb['kan_deltas'].shape}")

    # 5. Stage 2B: Train 6-step Bidirectional Discrete Flow Matching Student
    student, final_acc = train_discrete_flow_student(
        synth=synth,
        target_variants=target_variants,
        vocab_size=len(data["alphabet"]),
        device=device,
        num_seed_bins=32,
        num_states_a=32,
        num_states_b=16,
        num_steps=6,
        num_variants=8,
        epochs=args.student_epochs,
    )

    # 6. Export compact OpenType kernel weights
    tables = student.export_discrete_tables()
    out_path = Path(args.out_kernel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        alphabet=data["alphabet"],
        cb_coords=cb["cb_coords"],
        cb_speeds=cb["cb_speeds"],
        kan_deltas=cb["kan_deltas"],
        char_var_recipe=cb["char_var_recipe"],
        char_var_offset=cb["char_var_offset"],
        char_var_adv=cb["char_var_adv"],
        **tables,
    )
    print(f"\n=== EXPORTED KERNEL: {out_path} ({out_path.stat().st_size/1024:.1f} KiB) | student_acc={final_acc*100:.2f}% ===")


if __name__ == "__main__":
    main()

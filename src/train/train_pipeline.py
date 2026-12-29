"""
End-to-End Colab GPU Training & Post-Training Distillation Pipeline (v2) for FlowStroke:
  1. Preprocess full DeepWriting character-aligned multi-stroke dataset
  2. Stage 1: Train 1D DiT + Rectified Flow Matching Teacher (60 epochs, EMA)
  3. Stage 1.2 (Post-Training Reward Model): Train StrokeLegibilityCritic on real DeepWriting chars
  4. Stage 1.5 (Critic-Filtered Best-of-N Distillation): Sample Teacher across 256 wide SEED style
     anchors (spanning 2.2-sigma writer manifold) and filter/replace misread strokes (eliminating w->o!)
  5. Stage 2A: Build Legibility-Verified Atomic Stroke Codebook + 64-knot symmetric KAN gvar splines
     with Post-Quantization Critic Repair
  6. Stage 2B: Train 6-step Bidirectional Discrete Flow Matching Student (256 SEED bins, 12 variants)
  7. Export lossless discrete tables + stroke codebook to `weights/handwriting_kernel.npz`
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.data.deepwriting import CHAR_DIM, preprocess_deepwriting_npz
from src.models.discrete_flow import BRASPStrokeStudent
from src.models.dit_flow import HandwritingDiT
from src.models.legibility_critic import StrokeLegibilityCritic
from src.models.stroke_codebook import NUM_SLNT_KNOTS, NUM_STYL_KNOTS, build_stroke_codebook_and_recipes


def build_smooth_seed_manifold(writer_weights: np.ndarray, num_seed_bins: int = 256) -> np.ndarray:
    """
    Construct a wide, expressive 1D trajectory of `num_seed_bins` style vectors z(s)
    through the Teacher's learned writer embedding space using top 6 PCA components
    (radius up to 2.2 sigma) so sliding SEED across [0..32767] spans many distinct writers!
    """
    W = writer_weights.astype(np.float64)
    mean_w = W.mean(axis=0, keepdims=True)
    Xc = W - mean_w
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(6, len(S))
    std_pcs = S[:k] / math.sqrt(max(len(W) - 1, 1))
    pcs = Vt[:k]  # (k, style_dim)

    t = np.linspace(0.0, 1.0, num_seed_bins, endpoint=False)
    freqs = [1.0, 1.0, 2.0, 3.0, 5.0, 7.0][:k]
    phases = [0.0, 0.5 * np.pi, 0.4, 1.1, 0.7, 2.1][:k]
    amps = [2.1, 2.1, 1.5, 1.2, 0.9, 0.7][:k]
    cols = [a * np.cos(2.0 * np.pi * f * t + ph) for a, f, ph in zip(amps, freqs, phases)]
    coeffs = np.stack(cols, axis=-1) * std_pcs[None, :]
    z = mean_w + coeffs @ pcs
    return z.astype(np.float32)


def train_legibility_critic(
    data: Dict[str, np.ndarray],
    device: torch.device,
    epochs: int = 18,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> StrokeLegibilityCritic:
    """Train the Post-Training Character Legibility Critic on all real DeepWriting characters."""
    print(f"\n[Stage 1.2] Training Post-Training Legibility Critic on real DeepWriting characters...")
    mask = data["char_mask"].reshape(-1)
    cids = torch.from_numpy(data["char_ids"].reshape(-1)[mask]).long()
    vecs = torch.from_numpy(data["char_vecs"].reshape(-1, CHAR_DIM)[mask]).float()

    # 95/5 train/val split
    n = len(cids)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(42))
    n_val = max(1000, int(0.05 * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    tr_loader = DataLoader(TensorDataset(vecs[tr_idx], cids[tr_idx]), batch_size=batch_size, shuffle=True)
    val_vecs, val_cids = vecs[val_idx].to(device), cids[val_idx].to(device)

    critic = StrokeLegibilityCritic(vocab_size=len(data["alphabet"]), char_dim=CHAR_DIM, hidden=384).to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(tr_loader))

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        critic.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(critic(bx), by)
            loss.backward()
            opt.step()
            sched.step()
        if ep == 1 or ep % 6 == 0 or ep == epochs:
            critic.eval()
            with torch.no_grad():
                pred = critic(val_vecs).argmax(dim=-1)
                acc = float((pred == val_cids).float().mean().item())
            print(f"  Critic Epoch {ep:02d}/{epochs} | val_char_acc={acc*100:.2f}% | elapsed={time.perf_counter()-t0:.1f}s")

    critic.eval()
    return critic


def train_teacher(
    data: Dict[str, np.ndarray],
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 3e-4,
    ckpt_path: Path = Path("checkpoints/dit_teacher_v2.pt"),
) -> HandwritingDiT:
    print(f"\n[Stage 1] Training 1D DiT + Rectified Flow Matching Teacher on {device}...")
    char_ids = torch.from_numpy(data["char_ids"]).long()
    char_vecs = torch.from_numpy(data["char_vecs"]).float()
    char_mask = torch.from_numpy(data["char_mask"]).bool()
    writer_ids = torch.from_numpy(data["writer_ids"]).long()

    ds = TensorDataset(char_ids, char_vecs, char_mask, writer_ids)
    # Oversample sequences rich in real DeepWriting pen-down ligatures (up to 4.5x weight)
    lig_out = data.get("lig_out")
    if lig_out is not None:
        n_valid = np.maximum(data["char_mask"].sum(axis=1), 1)
        lig_ratio = lig_out.sum(axis=1) / n_valid
        weights = torch.from_numpy((1.0 + 3.5 * lig_ratio).astype(np.float64))
        sampler = WeightedRandomSampler(weights, num_samples=len(ds), replacement=True)
        loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, drop_last=True, num_workers=2, pin_memory=True)
    else:
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)

    vocab_size = len(data["alphabet"])
    num_writers = int(data["num_writers"])
    model = HandwritingDiT(
        vocab_size=vocab_size,
        num_writers=num_writers,
        char_dim=CHAR_DIM,
        d_model=256,
        n_heads=4,
        depth=6,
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

            with torch.no_grad():
                decay = min(0.996, (1 + step) / (10 + step))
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
def synthesize_critic_filtered_corpus(
    teacher: HandwritingDiT,
    critic: StrokeLegibilityCritic,
    data: Dict[str, np.ndarray],
    device: torch.device,
    num_seed_bins: int = 256,
    seqs_per_seed: int = 48,
    ode_steps: int = 24,
    best_of_n: int = 2,
) -> Dict[str, np.ndarray]:
    """
    Post-Training Best-of-N Rejection Sampling Distillation:
    Generates `best_of_n` candidate trajectories per (word, seed_bin) across all 256 SEED bins,
    scores every character with `StrokeLegibilityCritic`, picks the highest-legibility candidate
    for each token, and replaces any remaining misread token (e.g. w->o or noisy rare char)
    with a high-confidence real DeepWriting exemplar of that character!
    """
    print(f"\n[Stage 1.5] Critic-Filtered Best-of-{best_of_n} Distillation ({num_seed_bins} seeds x {seqs_per_seed} seqs)...")
    teacher.eval()
    critic.eval()

    writer_w = teacher.writer_emb.weight.detach().cpu().numpy()
    seed_styles = build_smooth_seed_manifold(writer_w, num_seed_bins=num_seed_bins)

    # Pre-index high-confidence real DeepWriting exemplars per char for rare/rejected fallback
    real_mask_flat = data["char_mask"].reshape(-1)
    real_cids_flat = data["char_ids"].reshape(-1)[real_mask_flat]
    real_vecs_flat = data["char_vecs"].reshape(-1, CHAR_DIM)[real_mask_flat]
    vocab_size = len(data["alphabet"])

    # Score real chars in chunks so fallback exemplars are guaranteed ultra-clean
    real_probs = np.zeros(len(real_cids_flat), dtype=np.float32)
    real_preds = np.zeros(len(real_cids_flat), dtype=np.int32)
    for st in range(0, len(real_cids_flat), 4096):
        ed = min(st + 4096, len(real_cids_flat))
        vx = torch.from_numpy(real_vecs_flat[st:ed]).to(device)
        cx = torch.from_numpy(real_cids_flat[st:ed]).long().to(device)
        pr, pd = critic.score_legibility(vx, cx)
        real_probs[st:ed] = pr.cpu().numpy()
        real_preds[st:ed] = pd.cpu().numpy()

    clean_real_by_cid: Dict[int, np.ndarray] = {}
    for cid in range(1, vocab_size):
        idxs = np.where((real_cids_flat == cid) & (real_preds == cid) & (real_probs >= 0.70))[0]
        if len(idxs) < 10:
            idxs = np.where(real_cids_flat == cid)[0]
        if len(idxs) > 0:
            clean_real_by_cid[cid] = real_vecs_flat[idxs]

    real_cids = data["char_ids"]
    real_masks = data["char_mask"]
    L = real_cids.shape[1]
    rng = np.random.default_rng(2026)

    # Add explicit balanced prompts covering all 69 ASCII chars (especially w, o, X, (, ), digits)
    all_valid_cids = list(range(1, vocab_size))
    extra_cids = []
    extra_masks = []
    for _ in range(512):
        seq = rng.choice(all_valid_cids, size=L, replace=True).astype(np.int32)
        extra_cids.append(seq)
        extra_masks.append(np.ones(L, dtype=bool))
    pool_cids = np.concatenate([real_cids, np.stack(extra_cids)], axis=0)
    pool_masks = np.concatenate([real_masks, np.stack(extra_masks)], axis=0)

    out_cids, out_masks, out_vecs, out_seed_bins = [], [], [], []
    total_tokens = 0
    raw_pass = 0
    bon_pass = 0
    replaced_cnt = 0

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = device.type == "cuda"

    t0 = time.perf_counter()
    for sb in range(num_seed_bins):
        idxs = rng.choice(len(pool_cids), size=seqs_per_seed, replace=False)
        cids_sb = pool_cids[idxs]
        masks_sb = pool_masks[idxs]
        b_cid = torch.from_numpy(cids_sb).long().to(device)
        b_msk = torch.from_numpy(masks_sb).bool().to(device)
        b_z = torch.from_numpy(seed_styles[sb]).to(device).unsqueeze(0).expand(seqs_per_seed, -1)

        # Sample Best-of-N candidates and pick highest Critic legibility per character!
        best_vec = None
        best_prob = None
        best_pred = None
        for cand_i in range(best_of_n):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                gen = teacher.sample(b_cid, b_z, valid_mask=b_msk, steps=ode_steps, guidance_scale=1.55)
            gen_f = gen.float()
            pr, pd = critic.score_legibility(gen_f.reshape(-1, CHAR_DIM), b_cid.reshape(-1))
            pr = pr.reshape(seqs_per_seed, L)
            pd = pd.reshape(seqs_per_seed, L)
            if cand_i == 0:
                raw_pass += int(((pd == b_cid) & b_msk).sum().item())
                best_vec, best_prob, best_pred = gen_f, pr, pd
            else:
                better = pr > best_prob
                best_vec = torch.where(better.unsqueeze(-1), gen_f, best_vec)
                best_prob = torch.where(better, pr, best_prob)
                best_pred = torch.where(better, pd, best_pred)

        total_tokens += int(b_msk.sum().item())
        bon_pass += int(((best_pred == b_cid) & b_msk).sum().item())

        # Replace any still-misclassified or low-confidence token (<0.55) with a clean real exemplar
        vec_np = best_vec.cpu().numpy()
        prob_np = best_prob.cpu().numpy()
        pred_np = best_pred.cpu().numpy()
        bad_pos = np.argwhere(masks_sb & ((pred_np != cids_sb) | (prob_np < 0.55)))
        for r_i, c_i in bad_pos:
            cid = int(cids_sb[r_i, c_i])
            if cid in clean_real_by_cid:
                bank = clean_real_by_cid[cid]
                vec_np[r_i, c_i] = bank[rng.integers(0, len(bank))]
                replaced_cnt += 1

        out_cids.append(cids_sb)
        out_masks.append(masks_sb)
        out_vecs.append(vec_np)
        out_seed_bins.append(np.full(seqs_per_seed, sb, dtype=np.int32))

        if (sb + 1) % 64 == 0 or sb == num_seed_bins - 1:
            print(
                f"  Generated {sb + 1}/{num_seed_bins} seed bins ({time.perf_counter()-t0:.1f}s) | "
                f"raw_legib={raw_pass/max(total_tokens,1)*100:.1f}% -> bon_legib={bon_pass/max(total_tokens,1)*100:.1f}% | "
                f"repaired={replaced_cnt/max(total_tokens,1)*100:.1f}%"
            )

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
    num_seed_bins: int = 256,
    num_states_a: int = 16,
    num_steps: int = 3,
    num_variants: int = 8,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 3e-2,
) -> Tuple[BRASPStrokeStudent, float]:
    print(f"\n[Stage 2B] Training v4 B-RASP Stroke Student ({num_seed_bins} SEED bins, {num_steps} L->R + LookupType 8 R->L layers, {num_variants} variants)...")
    cids = torch.from_numpy(synth["char_ids"]).long()
    masks = torch.from_numpy(synth["char_mask"]).bool()
    sbins = torch.from_numpy(synth["seed_bins"]).long()
    targets = torch.from_numpy(target_variants).long()

    ds = TensorDataset(cids, masks, sbins, targets)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    student = BRASPStrokeStudent(
        vocab_size=vocab_size,
        num_seed_bins=num_seed_bins,
        num_states_a=num_states_a,
        num_steps=num_steps,
        num_variants=num_variants,
    ).to(device)

    opt = torch.optim.Adam(student.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * len(loader), 1), eta_min=2e-3)

    t0 = time.perf_counter()
    acc = 0.0
    for ep in range(1, epochs + 1):
        student.train()
        frac = (ep - 1) / max(epochs - 1, 1)
        tau = 2.0 * (0.1 ** frac)
        ep_loss = 0.0

        for b_cid, b_msk, b_sb, b_tgt in loader:
            b_cid, b_msk, b_sb, b_tgt = b_cid.to(device), b_msk.to(device), b_sb.to(device), b_tgt.to(device)
            opt.zero_grad(set_to_none=True)
            logits = student(b_cid, b_sb, b_msk, tau=tau)

            ce = F.cross_entropy(logits[b_msk], b_tgt[b_msk])

            # Anti-collapse Marginal Entropy / Load-Balancing on readout[c, hA, v]
            # Encourages every character to use all variants evenly across hidden states hA!
            ro_probs = F.softmax(student.readout[1:], dim=-1)        # [V-1, S_A, M_var]
            marg = ro_probs.mean(dim=1).clamp(min=1e-6)              # [V-1, M_var]
            balance_loss = (marg * torch.log(marg)).sum(dim=-1).mean() + math.log(num_variants)

            loss = ce + 0.35 * balance_loss
            loss.backward()
            opt.step()
            scheduler.step()
            ep_loss += float(loss.item())

        if ep == 1 or ep % 5 == 0 or ep == epochs:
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
    parser = argparse.ArgumentParser(description="End-to-end Ductus v4 KAT + B-RASP + 2-Axis KAN training pipeline")
    parser.add_argument("--data-npz", default="data/deepwriting/deepwriting_training.npz")
    parser.add_argument("--out-kernel", default="weights/handwriting_kernel.npz")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--teacher-epochs", type=int, default=45)
    parser.add_argument("--critic-epochs", type=int, default=16)
    parser.add_argument("--student-epochs", type=int, default=28)
    parser.add_argument("--num-seed-bins", type=int, default=256)
    parser.add_argument("--seqs-per-seed", type=int, default=40)
    parser.add_argument("--num-variants", type=int, default=8)
    parser.add_argument("--codebook-size", type=int, default=560)
    parser.add_argument("--ode-steps", type=int, default=22)
    parser.add_argument("--best-of-n", type=int, default=2)
    parser.add_argument("--resume-teacher", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Ductus v4 Pipeline (KAT Teacher + B-RASP Student + 2-Axis KAN + CursivePos) | device={device} ===")

    # 0. Auto-download DeepWriting if missing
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
    lig_rate = float(data["lig_out"].sum() / max(data["char_mask"].sum(), 1))
    print(f"Loaded DeepWriting: {data['char_ids'].shape[0]} seqs, {len(data['alphabet'])} vocab, {int(data['num_writers'])} writers, real_lig_rate={lig_rate*100:.1f}% ({time.perf_counter()-t0:.1f}s)")

    # 2. Train or resume Stage 1 KAT (Kolmogorov-Arnold Transformer) Flow Matching Teacher
    if args.resume_teacher and Path(args.resume_teacher).exists():
        ckpt = torch.load(args.resume_teacher, map_location=device, weights_only=False)
        teacher = HandwritingDiT(
            vocab_size=int(ckpt["vocab_size"]),
            num_writers=int(ckpt["num_writers"]),
            char_dim=CHAR_DIM,
            d_model=256,
            n_heads=4,
            depth=6,
            style_dim=64,
        ).to(device)
        teacher.load_state_dict(ckpt["ema_state"])
        teacher.eval()
        print(f"Resumed trained KAT Teacher from {args.resume_teacher}")
    else:
        teacher = train_teacher(data, device=device, epochs=args.teacher_epochs, ckpt_path=Path("checkpoints/kat_teacher_v4.pt"))

    # 3. Train Post-Training Legibility Critic on real DeepWriting characters
    critic = train_legibility_critic(data, device=device, epochs=args.critic_epochs)

    # 4. Synthesize Critic-Filtered Best-of-N Distillation Corpus across 256 SEED bins
    synth = synthesize_critic_filtered_corpus(
        teacher,
        critic,
        data,
        device=device,
        num_seed_bins=args.num_seed_bins,
        seqs_per_seed=args.seqs_per_seed,
        ode_steps=args.ode_steps,
        best_of_n=args.best_of_n,
    )

    # 5. Stage 2A: Legibility-Verified Atomic Stroke Codebook + 2-Axis KAN (STYL, SLNT) + Cursive Anchors
    print("\n[Stage 2A] Building v4 Atomic Stroke Codebook + 2-Axis KAN (STYL, SLNT) + Cursive Anchors...")
    N, L = synth["char_ids"].shape
    mask_flat = synth["char_mask"].reshape(-1)
    cids_flat = synth["char_ids"].reshape(-1)[mask_flat]
    vecs_flat = synth["char_vecs"].reshape(-1, CHAR_DIM)[mask_flat]
    sbins_flat = np.repeat(synth["seed_bins"], L)[mask_flat]

    @torch.no_grad()
    def critic_fn(v_np: np.ndarray, c_np: np.ndarray):
        vx = torch.from_numpy(v_np).float().to(device)
        cx = torch.from_numpy(c_np).long().to(device)
        pr, pd = critic.score_legibility(vx, cx)
        return pr.cpu().numpy(), pd.cpu().numpy()

    cb = build_stroke_codebook_and_recipes(
        char_ids_flat=cids_flat,
        char_vecs_flat=vecs_flat,
        seed_bins_flat=sbins_flat,
        alphabet=data["alphabet"],
        num_variants=args.num_variants,
        codebook_size=args.codebook_size,
        num_seed_bins=args.num_seed_bins,
        num_styl_knots=NUM_STYL_KNOTS,
        num_slnt_knots=NUM_SLNT_KNOTS,
        critic_fn=critic_fn,
    )
    target_variants_flat = np.zeros(N * L, dtype=np.int32)
    target_variants_flat[mask_flat] = cb["sample_variant_labels"]
    target_variants = target_variants_flat.reshape(N, L)
    print(f"  Codebook built: {cb['cb_coords'].shape[0]} strokes | STYL {cb['kan_styl_deltas'].shape} | SLNT {cb['kan_slnt_deltas'].shape}")

    # 6. Stage 2B: Train v4 B-RASP Stroke Student
    student, final_acc = train_discrete_flow_student(
        synth=synth,
        target_variants=target_variants,
        vocab_size=len(data["alphabet"]),
        device=device,
        num_seed_bins=args.num_seed_bins,
        num_states_a=16,
        num_steps=3,
        num_variants=args.num_variants,
        epochs=args.student_epochs,
    )

    # 7. Export compact v4 OpenType kernel weights
    tables = student.export_discrete_tables()
    out_path = Path(args.out_kernel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        alphabet=data["alphabet"],
        cb_coords=cb["cb_coords"],
        cb_speeds=cb["cb_speeds"],
        cb_is_primary=cb["cb_is_primary"],
        cb_is_cursive=cb["cb_is_cursive"],
        cb_has_entry=cb["cb_has_entry"],
        cb_has_exit=cb["cb_has_exit"],
        cb_entry_pt_idx=cb["cb_entry_pt_idx"],
        cb_exit_pt_idx=cb["cb_exit_pt_idx"],
        kan_styl_deltas=cb["kan_styl_deltas"],
        kan_slnt_deltas=cb["kan_slnt_deltas"],
        char_var_recipe=cb["char_var_recipe"],
        char_var_adv=cb["char_var_adv"],
        **tables,
    )
    print(f"\n=== EXPORTED Ductus v4 KERNEL: {out_path} ({out_path.stat().st_size/1024:.1f} KiB) | student_acc={final_acc*100:.2f}% ===")


if __name__ == "__main__":
    main()

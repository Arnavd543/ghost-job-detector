"""Phase 3 knowledge distillation into sentence-transformers/all-MiniLM-L6-v2 student."""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from eval.metrics import evaluate_binary_predictions
from training.calibration import find_optimal_f1_threshold, fit_temperature, sigmoid_np
from training.dataset import (
    MultiTaskJobDataset,
    get_device,
    load_unified_splits,
    make_dynamic_collate_fn,
    pretokenize_head_tail,
    seed_everything,
)
from training.teacher import (
    DEFAULT_TEACHER_LOGITS_PATH,
    LengthBucketBatchSampler,
    _clear_device_cache,
    _save_logits_parquet,
    _sync_device,
    compute_masked_multitask_bce,
    evaluate_task_logits,
    predict_logits,
)

STUDENT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_STUDENT_DIR = Path("data/artifacts/student_fp32")
DEFAULT_STUDENT_LOGITS_PATH = Path("data/artifacts/student_logits.parquet")
DEFAULT_STUDENT_NO_KD_LOGITS_PATH = Path("data/artifacts/student_no_kd_logits.parquet")
DEFAULT_DISTILL_META_PATH = Path("data/artifacts/distill_run_meta.json")


def compute_binary_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask_scam: torch.Tensor,
    mask_ghost: torch.Tensor,
    *,
    temperature: float = 2.0,
    cross_task_kd_weight: float = 0.0,
) -> torch.Tensor:
    """Hinton-style masked binary soft-target KD loss scaled by T^2."""
    t_soft = torch.sigmoid(teacher_logits / temperature)
    per_elem = F.binary_cross_entropy_with_logits(
        student_logits / temperature,
        t_soft,
        reduction="none",
    ) * (temperature**2)

    terms: list[torch.Tensor] = []
    # In-domain masked KD (strictly matching teacher's trained task mask)
    active_scam = mask_scam.sum()
    if active_scam.item() > 0:
        terms.append((per_elem[:, 0] * mask_scam).sum() / active_scam)
    active_ghost = mask_ghost.sum()
    if active_ghost.item() > 0:
        terms.append((per_elem[:, 1] * mask_ghost).sum() / active_ghost)

    in_domain_kd = sum(terms) / len(terms) if terms else student_logits.sum() * 0.0

    if cross_task_kd_weight > 0.0:
        cross_terms: list[torch.Tensor] = []
        inv_scam = 1.0 - mask_scam
        inv_ghost = 1.0 - mask_ghost
        if inv_scam.sum().item() > 0:
            cross_terms.append((per_elem[:, 0] * inv_scam).sum() / inv_scam.sum())
        if inv_ghost.sum().item() > 0:
            cross_terms.append((per_elem[:, 1] * inv_ghost).sum() / inv_ghost.sum())
        if cross_terms:
            cross_kd = sum(cross_terms) / len(cross_terms)
            return in_domain_kd + cross_task_kd_weight * cross_kd

    return in_domain_kd


def _load_aligned_teacher_logits(
    splits: dict[str, pd.DataFrame],
    teacher_logits_path: Path,
) -> dict[str, np.ndarray]:
    t_df = pd.read_parquet(teacher_logits_path)
    out: dict[str, np.ndarray] = {}
    for split_name in ("train", "cal", "test"):
        sub = t_df.loc[t_df["split"] == split_name].set_index("row_id")
        target_ids = splits[split_name]["row_id"]
        if not target_ids.isin(sub.index).all():
            raise ValueError(f"Missing teacher logits for some rows in split {split_name!r}")
        aligned = sub.loc[target_ids, ["scam_logit", "ghost_logit"]].to_numpy(dtype=np.float32)
        out[split_name] = aligned
    return out


def train_student(
    splits: dict[str, pd.DataFrame],
    teacher_logits: dict[str, np.ndarray] | None,
    device: torch.device,
    *,
    tag: str,
    alpha: float,
    kd_temperature: float,
    cross_task_kd_weight: float,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    pos_weight_scam_cap: float,
    amp_dtype: torch.dtype | None = None,
    grad_accum_steps: int = 1,
    save_model_dir: Path | None = None,
    logits_out_path: Path | None = None,
) -> dict[str, Any]:
    seed_everything(seed)
    t_start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(STUDENT_MODEL_NAME)
    pad_id = int(tokenizer.pad_token_id)

    tok_ids = {
        name: pretokenize_head_tail(
            part["text"].tolist(),
            tokenizer,
            max_length=512,
            head_tokens=256,
            tail_tokens=256,
        )
        for name, part in splits.items()
    }

    train_df = splits["train"]
    cal_df = splits["cal"]
    test_df = splits["test"]

    e_train = train_df["dataset"] == "emscad"
    a_train = train_df["dataset"] == "ats"
    scam_pos = float((train_df.loc[e_train, "y_scam"] == 1.0).sum())
    scam_neg = float((train_df.loc[e_train, "y_scam"] == 0.0).sum())
    ghost_pos = float((train_df.loc[a_train, "y_ghost"] == 1.0).sum())
    ghost_neg = float((train_df.loc[a_train, "y_ghost"] == 0.0).sum())

    pw_scam = min(scam_neg / max(scam_pos, 1.0), pos_weight_scam_cap)
    pw_ghost = ghost_neg / max(ghost_pos, 1.0)
    pos_w_scam_t = torch.tensor(pw_scam, dtype=torch.float32, device=device)
    pos_w_ghost_t = torch.tensor(pw_ghost, dtype=torch.float32, device=device)

    train_ds = MultiTaskJobDataset(
        input_ids=tok_ids["train"],
        y_scam=train_df["y_scam"].to_numpy(),
        y_ghost=train_df["y_ghost"].to_numpy(),
        mask_scam=train_df["mask_scam"].to_numpy(),
        mask_ghost=train_df["mask_ghost"].to_numpy(),
        teacher_logits=teacher_logits["train"] if teacher_logits is not None else None,
    )
    sampler = LengthBucketBatchSampler(
        [len(x) for x in tok_ids["train"]], batch_size=batch_size, seed=seed
    )
    loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=make_dynamic_collate_fn(pad_id),
        num_workers=0,
    )

    config = AutoConfig.from_pretrained(STUDENT_MODEL_NAME)
    config.num_labels = 2
    config.problem_type = "multi_label_classification"
    config.id2label = {0: "scam", 1: "ghost"}
    config.label2id = {"scam": 0, "ghost": 1}
    model = AutoModelForSequenceClassification.from_pretrained(STUDENT_MODEL_NAME, config=config)
    model.to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(loader) / max(grad_accum_steps, 1))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.10 * total_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    e_cal_mask = (cal_df["dataset"] == "emscad").to_numpy()
    a_cal_mask = (cal_df["dataset"] == "ats").to_numpy()
    y_scam_cal = cal_df.loc[e_cal_mask, "y_scam"].to_numpy(dtype=np.int64)
    y_ghost_cal = cal_df.loc[a_cal_mask, "y_ghost"].to_numpy(dtype=np.int64)

    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_cal_logits: np.ndarray | None = None
    history: list[dict[str, Any]] = []

    print(
        f"\nTraining student [{tag}] params={n_params:,} alpha={alpha} "
        f"T_kd={kd_temperature} epochs={epochs} batch_size={batch_size} "
        f"grad_accum={grad_accum_steps} lr={lr}"
    )

    for epoch in range(1, epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        ep_t0 = time.perf_counter()
        loss_sum = 0.0
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y_scam = batch["y_scam"].to(device)
            y_ghost = batch["y_ghost"].to(device)
            mask_scam = batch["mask_scam"].to(device)
            mask_ghost = batch["mask_ghost"].to(device)

            if amp_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                logits = logits.float()
            else:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

            hard_loss = compute_masked_multitask_bce(
                logits, y_scam, y_ghost, mask_scam, mask_ghost, pos_w_scam_t, pos_w_ghost_t
            )
            if alpha > 0.0 and "teacher_logits" in batch:
                t_logits = batch["teacher_logits"].to(device)
                kd_loss = compute_binary_kd_loss(
                    logits,
                    t_logits,
                    mask_scam,
                    mask_ghost,
                    temperature=kd_temperature,
                    cross_task_kd_weight=cross_task_kd_weight,
                )
                loss = alpha * kd_loss + (1.0 - alpha) * hard_loss
            else:
                loss = hard_loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in [{tag}] ep {epoch} step {step}")

            (loss / grad_accum_steps).backward()
            if step % grad_accum_steps == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if device.type == "mps" and (step % 16 == 0 or step == len(loader)):
                    torch.mps.empty_cache()

            loss_sum += float(loss.item())
            n_steps += 1
            if step in (1, 10) or step % 150 == 0 or step == len(loader):
                _sync_device(device)
                mem_str = ""
                if device.type == "mps":
                    mem_str = f" drv={torch.mps.driver_allocated_memory() / 1e9:.2f}GB"
                print(
                    f"  [{tag} ep {epoch}/{epochs}] step {step}/{len(loader)} "
                    f"len={input_ids.shape[1]} loss={loss_sum / n_steps:.4f}"
                    f"{mem_str} elapsed={time.perf_counter() - ep_t0:.1f}s"
                )

        cal_logits = predict_logits(
            model,
            tok_ids["cal"],
            pad_id,
            device,
            batch_size=eval_batch_size,
            amp_dtype=amp_dtype,
        )
        e_cal_m = evaluate_binary_predictions(
            y_scam_cal, sigmoid_np(cal_logits[e_cal_mask, 0]), 0.5
        )
        a_cal_m = evaluate_binary_predictions(
            y_ghost_cal, sigmoid_np(cal_logits[a_cal_mask, 1]), 0.5
        )
        em_pr = float(e_cal_m["pr_auc"] or 0.0)
        at_pr = float(a_cal_m["pr_auc"] or 0.0)
        mean_pr = 0.5 * (em_pr + at_pr)
        ep_s = time.perf_counter() - ep_t0
        print(
            f"  [{tag} ep {epoch}/{epochs} done in {ep_s:.1f}s] "
            f"cal_emscad_pr={em_pr:.4f} cal_ats_pr={at_pr:.4f} mean_pr={mean_pr:.4f}"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / max(n_steps, 1),
                "cal_emscad_pr_auc": em_pr,
                "cal_ats_pr_auc": at_pr,
                "cal_mean_pr_auc": mean_pr,
                "epoch_seconds": ep_s,
            }
        )
        if mean_pr > best_score:
            best_score = mean_pr
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_cal_logits = cal_logits.copy()

    assert best_state is not None and best_cal_logits is not None
    model.load_state_dict(best_state)
    model.to(device)
    print(f"Best [{tag}] epoch={best_epoch} (cal mean PR-AUC={best_score:.4f})")

    if save_model_dir is not None:
        save_model_dir.mkdir(parents=True, exist_ok=True)
        model_cpu = model.to("cpu")
        model_cpu.save_pretrained(save_model_dir)
        tokenizer.save_pretrained(save_model_dir)
        # Reload verification
        reloaded = AutoModelForSequenceClassification.from_pretrained(save_model_dir)
        reloaded.eval()
        dummy_in = torch.tensor([[101, 2023, 2003, 1037, 3231, 102]], dtype=torch.long)
        dummy_mask = torch.ones_like(dummy_in)
        with torch.no_grad():
            dummy_out = reloaded(input_ids=dummy_in, attention_mask=dummy_mask).logits
        if tuple(dummy_out.shape) != (1, 2):
            raise AssertionError(f"Reloaded student shape mismatch: {tuple(dummy_out.shape)}")
        print(f"  Verified reload from {save_model_dir}: output shape={tuple(dummy_out.shape)}")
        del reloaded
        model.to(device)

    logits_by_split = {
        "cal": best_cal_logits,
        "train": predict_logits(
            model,
            tok_ids["train"],
            pad_id,
            device,
            batch_size=eval_batch_size,
            amp_dtype=amp_dtype,
        ),
        "test": predict_logits(
            model,
            tok_ids["test"],
            pad_id,
            device,
            batch_size=eval_batch_size,
            amp_dtype=amp_dtype,
        ),
    }

    if logits_out_path is not None:
        _save_logits_parquet(splits, logits_by_split, logits_out_path)
        print(f"  Saved logits to {logits_out_path}")

    temp_scam = fit_temperature(best_cal_logits[e_cal_mask, 0], y_scam_cal)
    temp_ghost = fit_temperature(best_cal_logits[a_cal_mask, 1], y_ghost_cal)
    thr_scam_cal = find_optimal_f1_threshold(
        y_scam_cal, sigmoid_np(best_cal_logits[e_cal_mask, 0] / temp_scam)
    )
    thr_ghost_cal = find_optimal_f1_threshold(
        y_ghost_cal, sigmoid_np(best_cal_logits[a_cal_mask, 1] / temp_ghost)
    )
    test_metrics = evaluate_task_logits(
        test_df,
        logits_by_split["test"],
        temp_scam=temp_scam,
        temp_ghost=temp_ghost,
        thr_scam_cal=thr_scam_cal,
        thr_ghost_cal=thr_ghost_cal,
    )

    wall_s = time.perf_counter() - t_start
    del model, best_state
    _clear_device_cache(device)

    return {
        "tag": tag,
        "model_name": STUDENT_MODEL_NAME,
        "n_params": n_params,
        "max_length": 512,
        "head_tokens": 256,
        "tail_tokens": 256,
        "alpha": alpha,
        "kd_temperature": kd_temperature,
        "cross_task_kd_weight": cross_task_kd_weight,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "pos_weight_scam": pw_scam,
        "pos_weight_ghost": pw_ghost,
        "temperature": {"scam": temp_scam, "ghost": temp_ghost},
        "optimal_f1_threshold_cal": {"scam": thr_scam_cal, "ghost": thr_ghost_cal},
        "wall_clock_seconds": wall_s,
        "history": history,
        "metrics_test": test_metrics,
        "logits_path": str(logits_out_path) if logits_out_path is not None else None,
        "model_dir": str(save_model_dir) if save_model_dir is not None else None,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill teacher into MiniLM-L6-v2 student.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--kd-temperature", type=float, default=2.0)
    parser.add_argument("--cross-task-kd-weight", type=float, default=0.0)
    parser.add_argument("--pos-weight-scam-cap", type=float, default=10.0)
    parser.add_argument("--amp-dtype", type=str, default="bf16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--teacher-logits", type=Path, default=DEFAULT_TEACHER_LOGITS_PATH)
    parser.add_argument("--student-dir", type=Path, default=DEFAULT_STUDENT_DIR)
    parser.add_argument("--student-logits-out", type=Path, default=DEFAULT_STUDENT_LOGITS_PATH)
    parser.add_argument("--no-kd-logits-out", type=Path, default=DEFAULT_STUDENT_NO_KD_LOGITS_PATH)
    parser.add_argument("--meta-out", type=Path, default=DEFAULT_DISTILL_META_PATH)
    parser.add_argument("--with-no-kd-ablation", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    seed_everything(args.seed)
    device = get_device()
    print(f"Distillation starting on device={device}")

    splits, split_meta = load_unified_splits(seed=args.seed)
    teacher_logits = _load_aligned_teacher_logits(splits, args.teacher_logits)

    dtype_map: dict[str, torch.dtype | None] = {
        "fp32": None,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }
    amp_dtype = dtype_map[args.amp_dtype] if device.type in ("mps", "cuda") else None

    kd_res = train_student(
        splits=splits,
        teacher_logits=teacher_logits,
        device=device,
        tag="student_kd",
        alpha=args.alpha,
        kd_temperature=args.kd_temperature,
        cross_task_kd_weight=args.cross_task_kd_weight,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        pos_weight_scam_cap=args.pos_weight_scam_cap,
        amp_dtype=amp_dtype,
        grad_accum_steps=args.grad_accum_steps,
        save_model_dir=args.student_dir,
        logits_out_path=args.student_logits_out,
    )

    em_kd = kd_res["metrics_test"]["emscad"]
    at_kd = kd_res["metrics_test"]["ats"]
    print(f"\nStudent KD TEST ({kd_res['wall_clock_seconds']:.1f}s):")
    print(
        f"  EMSCAD raw: PR-AUC={em_kd['raw_thr_05']['pr_auc']:.4f} "
        f"F1@0.5={em_kd['raw_thr_05']['macro_f1']:.4f} "
        f"Brier={em_kd['raw_thr_05']['brier_score']:.4f} ECE={em_kd['raw_thr_05']['ece']:.4f}"
    )
    print(
        f"  ATS    raw: PR-AUC={at_kd['raw_thr_05']['pr_auc']:.4f} "
        f"F1@0.5={at_kd['raw_thr_05']['macro_f1']:.4f} "
        f"Brier={at_kd['raw_thr_05']['brier_score']:.4f} ECE={at_kd['raw_thr_05']['ece']:.4f}"
    )

    no_kd_res: dict[str, Any] | None = None
    if args.with_no_kd_ablation:
        no_kd_res = train_student(
            splits=splits,
            teacher_logits=None,
            device=device,
            tag="student_no_kd",
            alpha=0.0,
            kd_temperature=args.kd_temperature,
            cross_task_kd_weight=0.0,
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            pos_weight_scam_cap=args.pos_weight_scam_cap,
            amp_dtype=amp_dtype,
            grad_accum_steps=args.grad_accum_steps,
            save_model_dir=None,
            logits_out_path=args.no_kd_logits_out,
        )
        em_nk = no_kd_res["metrics_test"]["emscad"]
        at_nk = no_kd_res["metrics_test"]["ats"]
        print(f"\nStudent NO-KD TEST ({no_kd_res['wall_clock_seconds']:.1f}s):")
        print(
            f"  EMSCAD raw: PR-AUC={em_nk['raw_thr_05']['pr_auc']:.4f} "
            f"F1@0.5={em_nk['raw_thr_05']['macro_f1']:.4f}"
        )
        print(
            f"  ATS    raw: PR-AUC={at_nk['raw_thr_05']['pr_auc']:.4f} "
            f"F1@0.5={at_nk['raw_thr_05']['macro_f1']:.4f}"
        )

    meta = {
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "device": str(device),
        "split_meta": split_meta,
        "student_kd": kd_res,
        "student_no_kd": no_kd_res,
    }
    args.meta_out.parent.mkdir(parents=True, exist_ok=True)
    with args.meta_out.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")
    print(f"Saved distillation metadata to {args.meta_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

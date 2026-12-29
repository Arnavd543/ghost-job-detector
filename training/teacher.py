"""Phase 2 teacher fine-tuning for masked multi-task [scam_logit, ghost_logit] detection."""

from __future__ import annotations

import argparse
import gc
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from eval.metrics import evaluate_binary_predictions, save_json_report
from training.calibration import find_optimal_f1_threshold, fit_temperature, sigmoid_np
from training.dataset import (
    MultiTaskJobDataset,
    get_device,
    load_unified_splits,
    make_dynamic_collate_fn,
    pretokenize_head_tail,
    seed_everything,
)

DEFAULT_TEACHER_LOGITS_PATH = Path("data/artifacts/teacher_logits.parquet")
DEFAULT_TEACHER_REPORT_PATH = Path("eval/reports/teacher.json")


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Shuffle mega-batches, sort by length inside each mega-batch, then shuffle batch order."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        seed: int = 42,
        mega_batch_mult: int = 32,
    ) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.mega_batch_mult = mega_batch_mult
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Any:
        rng = np.random.default_rng(self.seed + self.epoch)
        indices = rng.permutation(len(self.lengths))
        mega_size = self.batch_size * self.mega_batch_mult
        batches: list[list[int]] = []
        for start in range(0, len(indices), mega_size):
            chunk = indices[start : start + mega_size]
            chunk_sorted = sorted(chunk.tolist(), key=lambda i: self.lengths[i], reverse=True)
            for b_start in range(0, len(chunk_sorted), self.batch_size):
                batches.append(chunk_sorted[b_start : b_start + self.batch_size])
        batch_order = rng.permutation(len(batches))
        for b_idx in batch_order:
            yield batches[int(b_idx)]

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def compute_masked_multitask_bce(
    logits: torch.Tensor,
    y_scam: torch.Tensor,
    y_ghost: torch.Tensor,
    mask_scam: torch.Tensor,
    mask_ghost: torch.Tensor,
    pos_weight_scam: torch.Tensor,
    pos_weight_ghost: torch.Tensor,
) -> torch.Tensor:
    """Class-balanced masked BCE normalized separately per active task in the batch."""
    loss_terms: list[torch.Tensor] = []

    active_scam = mask_scam.sum()
    if active_scam.item() > 0:
        per_scam = F.binary_cross_entropy_with_logits(
            logits[:, 0], y_scam, pos_weight=pos_weight_scam, reduction="none"
        )
        loss_terms.append((per_scam * mask_scam).sum() / active_scam)

    active_ghost = mask_ghost.sum()
    if active_ghost.item() > 0:
        per_ghost = F.binary_cross_entropy_with_logits(
            logits[:, 1], y_ghost, pos_weight=pos_weight_ghost, reduction="none"
        )
        loss_terms.append((per_ghost * mask_ghost).sum() / active_ghost)

    if not loss_terms:
        return logits.sum() * 0.0
    return sum(loss_terms) / len(loss_terms)


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _clear_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _build_model(
    model_name: str,
    device: torch.device,
    *,
    freeze_bottom_layers: int = 0,
) -> tuple[torch.nn.Module, str]:
    config = AutoConfig.from_pretrained(model_name)
    config.num_labels = 2
    config.problem_type = "multi_label_classification"
    config.id2label = {0: "scam", 1: "ghost"}
    config.label2id = {"scam": 0, "ghost": 1}
    if hasattr(config, "reference_compile"):
        config.reference_compile = False

    attn_note = "default"
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            config=config,
            attn_implementation="sdpa",
            ignore_mismatched_sizes=True,
        )
        attn_note = "sdpa"
    except Exception:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            config=config,
            ignore_mismatched_sizes=True,
        )
        attn_note = "default"

    if freeze_bottom_layers > 0:
        base = model.base_model
        if hasattr(base, "embeddings"):
            for p in base.embeddings.parameters():
                p.requires_grad = False
        encoder = getattr(base, "encoder", None)
        if encoder is not None and hasattr(encoder, "layer"):
            for layer in encoder.layer[:freeze_bottom_layers]:
                for p in layer.parameters():
                    p.requires_grad = False

    model.to(device)
    return model, attn_note


def _probe_model_and_dtype(
    model_name: str,
    input_ids_sample: list[list[int]],
    pad_token_id: int,
    device: torch.device,
    batch_size: int,
    max_step_time_s: float,
) -> tuple[torch.dtype | None, float, str | None, torch.nn.Module | None, str]:
    """2-step MPS micro-benchmark comparing fp32 vs bf16/fp16 autocast for speed & NaN safety."""
    try:
        model, attn_note = _build_model(model_name, device)
    except Exception as exc:
        return None, float("inf"), f"load_failed: {type(exc).__name__}: {exc}", None, "none"

    collate = make_dynamic_collate_fn(pad_token_id)
    sample_items = [
        {
            "input_ids": ids,
            "y_scam": float(i % 2),
            "y_ghost": float((i + 1) % 2),
            "mask_scam": 1.0 if i % 2 == 0 else 0.0,
            "mask_ghost": 1.0 if i % 2 == 1 else 0.0,
        }
        for i, ids in enumerate(input_ids_sample[: batch_size * 2])
    ]
    batch = collate(sample_items[:batch_size])
    batch = {k: v.to(device) for k, v in batch.items()}
    pos_w = torch.tensor(2.0, device=device)

    candidates: list[tuple[str, torch.dtype | None]] = [("fp32", None)]
    if device.type in ("mps", "cuda"):
        candidates.extend([("bf16", torch.bfloat16), ("fp16", torch.float16)])

    timings: dict[str, float] = {}
    chosen_dtype: torch.dtype | None = None
    best_time = float("inf")
    last_err: str | None = None

    for label, amp_dtype in candidates:
        try:
            opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
            model.train()
            step_times: list[float] = []
            valid = True
            # 1 warmup + 2 timed steps
            for step in range(3):
                opt.zero_grad(set_to_none=True)
                t0 = time.perf_counter()
                if amp_dtype is not None:
                    with torch.autocast(device_type=device.type, dtype=amp_dtype):
                        out = model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                        )
                        loss = compute_masked_multitask_bce(
                            out.logits.float(),
                            batch["y_scam"],
                            batch["y_ghost"],
                            batch["mask_scam"],
                            batch["mask_ghost"],
                            pos_w,
                            pos_w,
                        )
                else:
                    out = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                    )
                    loss = compute_masked_multitask_bce(
                        out.logits,
                        batch["y_scam"],
                        batch["y_ghost"],
                        batch["mask_scam"],
                        batch["mask_ghost"],
                        pos_w,
                        pos_w,
                    )
                if not torch.isfinite(loss):
                    last_err = f"{label}: non-finite loss {loss.item()}"
                    valid = False
                    break
                loss.backward()
                grad_ok = True
                for p in model.parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        grad_ok = False
                        break
                if not grad_ok:
                    last_err = f"{label}: non-finite gradients"
                    valid = False
                    break
                opt.step()
                _sync_device(device)
                elapsed = time.perf_counter() - t0
                if step >= 1:
                    step_times.append(elapsed)
            del opt
            if valid and step_times:
                avg_t = float(np.mean(step_times))
                timings[label] = avg_t
                print(
                    f"  [probe] {model_name} dtype={label} attn={attn_note} avg={avg_t:.3f}s/step"
                )
        except Exception as exc:
            last_err = f"{label}: {type(exc).__name__}: {exc}"
            print(f"  [probe] {model_name} dtype={label} failed: {last_err}")
            _clear_device_cache(device)

    if not timings:
        del model
        _clear_device_cache(device)
        return None, float("inf"), f"all_dtypes_failed ({last_err})", None, attn_note

    # Prefer fp32 unless bf16/fp16 is genuinely faster (> 10% speedup)
    fp32_t = timings.get("fp32", float("inf"))
    best_label = "fp32" if "fp32" in timings else next(iter(timings))
    best_time = timings[best_label]
    for cand_label in ("bf16", "fp16"):
        if cand_label in timings and timings[cand_label] < fp32_t * 0.90:
            if timings[cand_label] < best_time:
                best_label = cand_label
                best_time = timings[cand_label]

    chosen_dtype = (
        None
        if best_label == "fp32"
        else (torch.bfloat16 if best_label == "bf16" else torch.float16)
    )

    if best_time > max_step_time_s:
        del model
        _clear_device_cache(device)
        return (
            None,
            best_time,
            f"too_slow: {best_time:.3f}s/step > {max_step_time_s:.3f}s/step (dtype={best_label})",
            None,
            attn_note,
        )

    # Re-initialize clean weights after probe steps
    del model
    _clear_device_cache(device)
    print(f"  [probe] selected {model_name} dtype={best_label} ({best_time:.3f}s/step)")
    return chosen_dtype, best_time, None, None, attn_note


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    input_ids: list[list[int]],
    pad_token_id: int,
    device: torch.device,
    *,
    batch_size: int = 64,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """Run deterministic inference sorted by length, returning logits aligned to input order."""
    model.eval()
    n = len(input_ids)
    order = np.argsort([-len(x) for x in input_ids])
    out_logits = np.empty((n, 2), dtype=np.float32)

    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        seqs = [input_ids[int(i)] for i in idxs]
        max_len = max(len(s) for s in seqs)
        if max_len % 8 != 0:
            max_len = ((max_len // 8) + 1) * 8
        ids_t = torch.full((len(seqs), max_len), pad_token_id, dtype=torch.long)
        mask_t = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for row_i, s in enumerate(seqs):
            ids_t[row_i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask_t[row_i, : len(s)] = 1
        ids_t = ids_t.to(device)
        mask_t = mask_t.to(device)
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(input_ids=ids_t, attention_mask=mask_t).logits.float()
        else:
            logits = model(input_ids=ids_t, attention_mask=mask_t).logits
        out_logits[idxs] = logits.detach().cpu().numpy().astype(np.float32)
    return out_logits


def evaluate_task_logits(
    df: pd.DataFrame,
    logits: np.ndarray,
    *,
    temp_scam: float,
    temp_ghost: float,
    thr_scam_cal: float,
    thr_ghost_cal: float,
) -> dict[str, Any]:
    """Compute full raw, temp-scaled, optimal-threshold, and per-ATS-source metrics."""
    e_mask = (df["dataset"] == "emscad").to_numpy()
    a_mask = (df["dataset"] == "ats").to_numpy()

    y_scam = df.loc[e_mask, "y_scam"].to_numpy(dtype=np.int64)
    z_scam = logits[e_mask, 0].astype(np.float64)
    p_scam_raw = sigmoid_np(z_scam)
    p_scam_cal = sigmoid_np(z_scam / temp_scam)

    y_ghost = df.loc[a_mask, "y_ghost"].to_numpy(dtype=np.int64)
    z_ghost = logits[a_mask, 1].astype(np.float64)
    p_ghost_raw = sigmoid_np(z_ghost)
    p_ghost_cal = sigmoid_np(z_ghost / temp_ghost)

    per_source: dict[str, Any] = {}
    ats_df = df.loc[a_mask]
    for src in sorted(ats_df["source"].astype(str).unique()):
        s_mask = (ats_df["source"].astype(str) == src).to_numpy()
        if int(s_mask.sum()) == 0:
            continue
        per_source[src] = {
            "raw_thr_05": evaluate_binary_predictions(y_ghost[s_mask], p_ghost_raw[s_mask], 0.5),
            "temp_scaled_thr_05": evaluate_binary_predictions(
                y_ghost[s_mask], p_ghost_cal[s_mask], 0.5
            ),
            "temp_scaled_opt_f1": evaluate_binary_predictions(
                y_ghost[s_mask], p_ghost_cal[s_mask], thr_ghost_cal
            ),
        }

    return {
        "emscad": {
            "raw_thr_05": evaluate_binary_predictions(y_scam, p_scam_raw, 0.5),
            "temp_scaled_thr_05": evaluate_binary_predictions(y_scam, p_scam_cal, 0.5),
            "temp_scaled_opt_f1": evaluate_binary_predictions(y_scam, p_scam_cal, thr_scam_cal),
        },
        "ats": {
            "raw_thr_05": evaluate_binary_predictions(y_ghost, p_ghost_raw, 0.5),
            "temp_scaled_thr_05": evaluate_binary_predictions(y_ghost, p_ghost_cal, 0.5),
            "temp_scaled_opt_f1": evaluate_binary_predictions(y_ghost, p_ghost_cal, thr_ghost_cal),
        },
        "ats_by_source": per_source,
    }


def _train_single_teacher(
    model_name: str,
    max_length: int,
    splits: dict[str, pd.DataFrame],
    device: torch.device,
    *,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    amp_dtype: torch.dtype | None,
    attn_note: str,
    pos_weight_scam_cap: float,
    freeze_bottom_layers: int = 0,
) -> dict[str, Any]:
    seed_everything(seed)
    t_start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    half = max_length // 2
    print(f"Tokenizing splits for {model_name} (max_length={max_length}, head/tail={half})...")
    t_tok = time.perf_counter()
    tok_ids = {
        name: pretokenize_head_tail(
            part["text"].tolist(),
            tokenizer,
            max_length=max_length,
            head_tokens=half,
            tail_tokens=max_length - half,
        )
        for name, part in splits.items()
    }
    print(f"  tokenization finished in {time.perf_counter() - t_tok:.1f}s")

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
    print(f"  pos_weight: scam={pw_scam:.3f} (cap={pos_weight_scam_cap}), ghost={pw_ghost:.3f}")

    train_ds = MultiTaskJobDataset(
        input_ids=tok_ids["train"],
        y_scam=train_df["y_scam"].to_numpy(),
        y_ghost=train_df["y_ghost"].to_numpy(),
        mask_scam=train_df["mask_scam"].to_numpy(),
        mask_ghost=train_df["mask_ghost"].to_numpy(),
    )
    lengths = [len(x) for x in tok_ids["train"]]
    sampler = LengthBucketBatchSampler(lengths, batch_size=batch_size, seed=seed)
    loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=make_dynamic_collate_fn(pad_id),
        num_workers=0,
    )

    model, _ = _build_model(model_name, device, freeze_bottom_layers=freeze_bottom_layers)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = int(sum(p.numel() for p in trainable_params))
    n_params = int(sum(p.numel() for p in model.parameters()))
    print(
        f"  trainable params: {n_trainable:,} / {n_params:,} "
        f"(freeze_bottom_layers={freeze_bottom_layers})"
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    total_steps = len(loader) * epochs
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

    for epoch in range(1, epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        ep_t0 = time.perf_counter()
        loss_sum = 0.0
        n_steps = 0

        for step, batch in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y_scam = batch["y_scam"].to(device)
            y_ghost = batch["y_ghost"].to(device)
            mask_scam = batch["mask_scam"].to(device)
            mask_ghost = batch["mask_ghost"].to(device)

            if amp_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    logits = model(
                        input_ids=input_ids, attention_mask=attention_mask
                    ).logits.float()
                    loss = compute_masked_multitask_bce(
                        logits, y_scam, y_ghost, mask_scam, mask_ghost, pos_w_scam_t, pos_w_ghost_t
                    )
            else:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = compute_masked_multitask_bce(
                    logits, y_scam, y_ghost, mask_scam, mask_ghost, pos_w_scam_t, pos_w_ghost_t
                )

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} step {step}: {loss.item()}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            loss_sum += float(loss.item())
            n_steps += 1
            if step % 100 == 0 or step == len(loader):
                _sync_device(device)
                elapsed = time.perf_counter() - ep_t0
                print(
                    f"  [teacher ep {epoch}/{epochs}] step {step}/{len(loader)} "
                    f"loss={loss_sum / n_steps:.4f} elapsed={elapsed:.1f}s"
                )

        cal_logits = predict_logits(
            model,
            tok_ids["cal"],
            pad_id,
            device,
            batch_size=eval_batch_size,
            amp_dtype=amp_dtype,
        )
        e_cal_metrics = evaluate_binary_predictions(
            y_scam_cal, sigmoid_np(cal_logits[e_cal_mask, 0]), 0.5
        )
        a_cal_metrics = evaluate_binary_predictions(
            y_ghost_cal, sigmoid_np(cal_logits[a_cal_mask, 1]), 0.5
        )
        emscad_pr = float(e_cal_metrics["pr_auc"] or 0.0)
        ats_pr = float(a_cal_metrics["pr_auc"] or 0.0)
        mean_pr = 0.5 * (emscad_pr + ats_pr)
        ep_elapsed = time.perf_counter() - ep_t0
        print(
            f"  [teacher ep {epoch}/{epochs} done in {ep_elapsed:.1f}s] "
            f"cal_emscad_pr={emscad_pr:.4f} cal_ats_pr={ats_pr:.4f} mean_pr={mean_pr:.4f}"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / max(n_steps, 1),
                "cal_emscad_pr_auc": emscad_pr,
                "cal_ats_pr_auc": ats_pr,
                "cal_mean_pr_auc": mean_pr,
                "epoch_seconds": ep_elapsed,
            }
        )
        if mean_pr > best_score:
            best_score = mean_pr
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_cal_logits = cal_logits.copy()

        _clear_device_cache(device)

    assert best_state is not None and best_cal_logits is not None
    model.load_state_dict(best_state)
    model.to(device)
    print(f"Selected best teacher epoch={best_epoch} (cal mean PR-AUC={best_score:.4f})")

    # Fit post-hoc temperature & F1 thresholds strictly on cal
    temp_scam = fit_temperature(best_cal_logits[e_cal_mask, 0], y_scam_cal)
    temp_ghost = fit_temperature(best_cal_logits[a_cal_mask, 1], y_ghost_cal)
    thr_scam_cal = find_optimal_f1_threshold(
        y_scam_cal, sigmoid_np(best_cal_logits[e_cal_mask, 0] / temp_scam)
    )
    thr_ghost_cal = find_optimal_f1_threshold(
        y_ghost_cal, sigmoid_np(best_cal_logits[a_cal_mask, 1] / temp_ghost)
    )

    print("Exporting teacher soft logits for train/cal/test...")
    logits_by_split: dict[str, np.ndarray] = {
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

    total_wall = time.perf_counter() - t_start
    cal_metrics = evaluate_task_logits(
        cal_df,
        logits_by_split["cal"],
        temp_scam=temp_scam,
        temp_ghost=temp_ghost,
        thr_scam_cal=thr_scam_cal,
        thr_ghost_cal=thr_ghost_cal,
    )
    test_metrics = evaluate_task_logits(
        test_df,
        logits_by_split["test"],
        temp_scam=temp_scam,
        temp_ghost=temp_ghost,
        thr_scam_cal=thr_scam_cal,
        thr_ghost_cal=thr_ghost_cal,
    )

    n_params = int(sum(p.numel() for p in model.parameters()))
    del model, best_state
    _clear_device_cache(device)

    return {
        "model_name": model_name,
        "n_params": n_params,
        "n_trainable_params": n_trainable,
        "freeze_bottom_layers": freeze_bottom_layers,
        "max_length": max_length,
        "attn_implementation": attn_note,
        "dtype": "fp32" if amp_dtype is None else str(amp_dtype).replace("torch.", ""),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "pos_weight_scam": pw_scam,
        "pos_weight_ghost": pw_ghost,
        "wall_clock_seconds": total_wall,
        "temperature": {"scam": temp_scam, "ghost": temp_ghost},
        "optimal_f1_threshold_cal": {"scam": thr_scam_cal, "ghost": thr_ghost_cal},
        "history": history,
        "metrics_cal": cal_metrics,
        "metrics_test": test_metrics,
        "logits_by_split": logits_by_split,
    }


def _save_logits_parquet(
    splits: dict[str, pd.DataFrame],
    logits_by_split: dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    frames: list[pd.DataFrame] = []
    for split_name in ("train", "cal", "test"):
        df = splits[split_name]
        lg = logits_by_split[split_name]
        frames.append(
            pd.DataFrame(
                {
                    "row_id": df["row_id"].to_numpy(),
                    "split": split_name,
                    "dataset": df["dataset"].to_numpy(),
                    "source": df["source"].to_numpy(),
                    "scam_logit": lg[:, 0].astype(np.float32),
                    "ghost_logit": lg[:, 1].astype(np.float32),
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)
    return output_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Phase 2 multi-task teacher model.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-step-time-s", type=float, default=1.5)
    parser.add_argument("--pos-weight-scam-cap", type=float, default=10.0)
    parser.add_argument("--primary-model", type=str, default="answerdotai/ModernBERT-base")
    parser.add_argument("--primary-max-length", type=int, default=768)
    parser.add_argument("--freeze-bottom-layers", type=int, default=0)
    parser.add_argument(
        "--amp-dtype", type=str, default="auto", choices=["auto", "fp32", "bf16", "fp16"]
    )
    parser.add_argument("--skip-probe", action="store_true")
    parser.add_argument("--fallback-note", type=str, default=None)
    parser.add_argument("--logits-out", type=Path, default=DEFAULT_TEACHER_LOGITS_PATH)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_TEACHER_REPORT_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    seed_everything(args.seed)
    device = get_device()
    print(f"Teacher training starting on device={device}")

    splits, split_meta = load_unified_splits(seed=args.seed)
    print("Unified splits:", split_meta["combined_counts"])
    print("Split invariants:", split_meta["split_invariants"])

    candidates = [
        (args.primary_model, args.primary_max_length, args.batch_size, args.lr),
        ("microsoft/deberta-v3-small", 512, args.batch_size, 3e-5),
        ("roberta-base", 512, args.batch_size, 2e-5),
    ]

    fallback_reasons: list[dict[str, str]] = []
    if args.fallback_note:
        fallback_reasons.append({"model_name": "prior_probe", "reason": args.fallback_note})
    result: dict[str, Any] | None = None

    if args.skip_probe:
        dtype_map: dict[str, torch.dtype | None] = {
            "fp32": None,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "auto": torch.bfloat16 if device.type == "mps" else None,
        }
        chosen_dtype = dtype_map[args.amp_dtype]
        print(
            f"Direct teacher run (skip_probe): {args.primary_model} "
            f"max_length={args.primary_max_length} bsz={args.batch_size} "
            f"frz={args.freeze_bottom_layers} amp={args.amp_dtype}"
        )
        result = _train_single_teacher(
            model_name=args.primary_model,
            max_length=args.primary_max_length,
            splits=splits,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            amp_dtype=chosen_dtype,
            attn_note="sdpa",
            pos_weight_scam_cap=args.pos_weight_scam_cap,
            freeze_bottom_layers=args.freeze_bottom_layers,
        )
        candidates = []

    for model_name, max_len, bsz, lr in candidates:
        print(f"\nProbing teacher candidate: {model_name} (max_length={max_len}, batch_size={bsz})")
        try:
            tok = AutoTokenizer.from_pretrained(model_name)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            sample_ids = pretokenize_head_tail(
                splits["train"]["text"].iloc[: bsz * 2].tolist(),
                tok,
                max_length=max_len,
                head_tokens=max_len // 2,
                tail_tokens=max_len - max_len // 2,
            )
            amp_dtype, step_t, reason, _, attn_note = _probe_model_and_dtype(
                model_name=model_name,
                input_ids_sample=sample_ids,
                pad_token_id=int(tok.pad_token_id),
                device=device,
                batch_size=bsz,
                max_step_time_s=args.max_step_time_s,
            )
        except Exception as exc:
            reason = f"tokenizer_or_probe_failed: {type(exc).__name__}: {exc}"
            amp_dtype, step_t, attn_note = None, float("inf"), "none"

        if reason is not None:
            print(f"  Skipping {model_name}: {reason}")
            fallback_reasons.append({"model_name": model_name, "reason": reason})
            continue

        est_total_min = (len(splits["train"]) / bsz) * args.epochs * step_t / 60.0
        print(f"  Estimated train wall-clock: ~{est_total_min:.1f} min")

        try:
            result = _train_single_teacher(
                model_name=model_name,
                max_length=max_len,
                splits=splits,
                device=device,
                epochs=args.epochs,
                batch_size=bsz,
                eval_batch_size=args.eval_batch_size,
                lr=lr,
                weight_decay=args.weight_decay,
                seed=args.seed,
                amp_dtype=amp_dtype,
                attn_note=attn_note,
                pos_weight_scam_cap=args.pos_weight_scam_cap,
            )
            break
        except Exception as exc:
            reason = f"training_failed: {type(exc).__name__}: {exc}"
            print(f"  Candidate {model_name} failed during training: {reason}")
            fallback_reasons.append({"model_name": model_name, "reason": reason})
            _clear_device_cache(device)

    if result is None:
        raise RuntimeError(f"All teacher candidates failed: {fallback_reasons}")

    logits_by_split = result.pop("logits_by_split")
    logits_path = _save_logits_parquet(splits, logits_by_split, args.logits_out)

    em_t = result["metrics_test"]["emscad"]
    at_t = result["metrics_test"]["ats"]
    print(f"\nTeacher ({result['model_name']}) TEST results:")
    print(
        f"  EMSCAD raw: PR-AUC={em_t['raw_thr_05']['pr_auc']:.4f} "
        f"ROC-AUC={em_t['raw_thr_05']['roc_auc']:.4f} "
        f"F1@0.5={em_t['raw_thr_05']['macro_f1']:.4f} "
        f"Brier={em_t['raw_thr_05']['brier_score']:.4f} ECE={em_t['raw_thr_05']['ece']:.4f}"
    )
    print(
        f"  EMSCAD cal: PR-AUC={em_t['temp_scaled_thr_05']['pr_auc']:.4f} "
        f"F1@0.5={em_t['temp_scaled_thr_05']['macro_f1']:.4f} "
        f"F1@opt({result['optimal_f1_threshold_cal']['scam']:.3f})="
        f"{em_t['temp_scaled_opt_f1']['macro_f1']:.4f} "
        f"Brier={em_t['temp_scaled_thr_05']['brier_score']:.4f} "
        f"ECE={em_t['temp_scaled_thr_05']['ece']:.4f}"
    )
    print(
        f"  ATS    raw: PR-AUC={at_t['raw_thr_05']['pr_auc']:.4f} "
        f"ROC-AUC={at_t['raw_thr_05']['roc_auc']:.4f} "
        f"F1@0.5={at_t['raw_thr_05']['macro_f1']:.4f} "
        f"Brier={at_t['raw_thr_05']['brier_score']:.4f} ECE={at_t['raw_thr_05']['ece']:.4f}"
    )
    print(
        f"  ATS    cal: PR-AUC={at_t['temp_scaled_thr_05']['pr_auc']:.4f} "
        f"F1@0.5={at_t['temp_scaled_thr_05']['macro_f1']:.4f} "
        f"F1@opt({result['optimal_f1_threshold_cal']['ghost']:.3f})="
        f"{at_t['temp_scaled_opt_f1']['macro_f1']:.4f} "
        f"Brier={at_t['temp_scaled_thr_05']['brier_score']:.4f} "
        f"ECE={at_t['temp_scaled_thr_05']['ece']:.4f}"
    )
    print(f"  Wall-clock: {result['wall_clock_seconds']:.1f}s")
    print(f"  Logits saved: {logits_path}")

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "device": str(device),
        "fallback_reason": fallback_reasons if fallback_reasons else None,
        "logits_path": str(logits_path),
        "split_meta": split_meta,
        **result,
    }
    report_path = save_json_report(report, args.report_out)
    print(f"  Report saved: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

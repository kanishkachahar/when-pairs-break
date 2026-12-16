"""M2: bert-base-uncased fine-tuned via a plain PyTorch loop + validation temperature scaling.

Explicitly avoids Hugging Face ``Trainer`` per project specification. Supports Apple Silicon MPS,
CUDA, and CPU. Seeds are fixed and recorded (noting that MPS kernels may not be bit-for-bit
deterministic across hardware/driver versions).
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from whenpairs.nlp.calibration import compute_macro_f1


def set_all_seeds(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch (CPU/CUDA/MPS) random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def resolve_torch_device(preferred: str | None = None) -> torch.device:
    """Resolve execution device (prefer MPS on Apple Silicon, then CUDA, then CPU)."""
    if preferred is not None:
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class TokenizedTextDataset(Dataset[dict[str, torch.Tensor]]):
    """In-memory tokenized dataset for plain PyTorch DataLoader."""

    def __init__(
        self,
        encodings: dict[str, torch.Tensor],
        labels: np.ndarray | None = None,
    ) -> None:
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = None if labels is None else torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item: dict[str, torch.Tensor] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


def fit_temperature_scaling(
    val_logits: np.ndarray,
    y_val: np.ndarray,
    bounds: tuple[float, float] = (0.05, 10.0),
) -> tuple[float, float, float]:
    """Fit scalar temperature T > 0 minimizing validation NLL via exact 1D bounded optimization.

    Returns ``(best_temperature, nll_before_T1, nll_after_T)``.
    """
    logits = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(y_val, dtype=int)
    idx = np.arange(len(y))

    def _nll(temp: float) -> float:
        scaled = logits / float(temp)
        lsm = log_softmax(scaled, axis=1)
        return float(-np.mean(lsm[idx, y]))

    nll_before = _nll(1.0)
    res = minimize_scalar(_nll, bounds=bounds, method="bounded")
    best_t = float(res.x)
    nll_after = _nll(best_t)
    if nll_after > nll_before:
        return 1.0, nll_before, nll_before
    return best_t, nll_before, nll_after


def logits_to_proba(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Convert raw logits to calibrated probabilities via ``softmax(logits / temperature)``."""
    arr = np.asarray(logits, dtype=np.float64) / float(temperature)
    return np.asarray(softmax(arr, axis=1), dtype=np.float64)


@dataclass
class BertSentimentModel:
    """Fine-tuned BERT sequence classifier with validation-fitted temperature scaling."""

    model: nn.Module
    tokenizer: Any
    device: torch.device
    model_name: str
    max_length: int
    temperature: float
    best_epoch: int
    best_val_loss: float
    val_macro_f1: float
    val_nll_before_ts: float
    val_nll_after_ts: float
    epoch_history: list[dict[str, float]]
    train_seconds: float
    seed: int

    def predict_logits(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        """Run length-sorted batched inference returning raw (N, 3) logits in input order."""
        n = len(texts)
        if n == 0:
            return np.zeros((0, 3), dtype=np.float64)
        self.model.eval()
        # Sort by character length to minimize padding waste (exact unsort preserves input order)
        order = sorted(range(n), key=lambda i: len(texts[i]))
        out_logits = np.zeros((n, 3), dtype=np.float64)
        with torch.no_grad():
            for start in range(0, n, batch_size):
                batch_idx = order[start : start + batch_size]
                batch_texts = [texts[i] for i in batch_idx]
                enc = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(self.device)
                attention_mask = enc["attention_mask"].to(self.device)
                out = self.model(input_ids=input_ids, attention_mask=attention_mask)
                out_logits[batch_idx] = out.logits.detach().cpu().numpy().astype(np.float64)
        return out_logits

    def predict_proba_uncalibrated(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        """Return uncalibrated softmax probabilities (T = 1.0)."""
        return logits_to_proba(self.predict_logits(texts, batch_size=batch_size), temperature=1.0)

    def predict_proba(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        """Return temperature-scaled (N, 3) class probabilities."""
        return logits_to_proba(
            self.predict_logits(texts, batch_size=batch_size), temperature=self.temperature
        )

    def predict(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        """Return predicted class IDs in {0, 1, 2}."""
        return np.asarray(
            np.argmax(self.predict_logits(texts, batch_size=batch_size), axis=1), dtype=int
        )

    def save_checkpoint(self, path: Path) -> Path:
        """Persist fine-tuned weights and temperature scalar to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "temperature": self.temperature,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "val_macro_f1": self.val_macro_f1,
            "seed": self.seed,
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
        }
        torch.save(payload, path)
        return path


def train_bert_pytorch(
    train_texts: list[str],
    y_train: np.ndarray,
    val_texts: list[str],
    y_val: np.ndarray,
    model_name: str = "bert-base-uncased",
    max_length: int = 128,
    batch_size: int = 32,
    learning_rate: float = 2.0e-5,
    weight_decay: float = 0.01,
    epochs: int = 4,
    seed: int = 42,
    device_name: str | None = None,
    checkpoint_path: Path | None = None,
) -> BertSentimentModel:
    """Fine-tune BERT with a plain PyTorch loop, selecting best epoch by validation loss."""
    t0 = time.perf_counter()
    set_all_seeds(seed)
    device = resolve_torch_device(device_name)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_enc = tokenizer(
        train_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    val_enc = tokenizer(
        val_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    train_ds = TokenizedTextDataset(train_enc, y_train)
    val_ds = TokenizedTextDataset(val_enc, y_val)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
    model.to(device)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped_params = [
        {
            "params": [
                p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=learning_rate)
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = int(0.10 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    best_val_logits: np.ndarray | None = None
    epoch_history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        n_train_seen = 0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            bs = int(labels.size(0))
            train_loss_sum += float(loss.item()) * bs
            n_train_seen += bs

        # Validation pass
        model.eval()
        val_loss_sum = 0.0
        n_val_seen = 0
        val_logits_parts: list[np.ndarray] = []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                bs = int(labels.size(0))
                val_loss_sum += float(loss.item()) * bs
                n_val_seen += bs
                val_logits_parts.append(outputs.logits.detach().cpu().numpy().astype(np.float64))

        val_logits_ep = np.vstack(val_logits_parts)
        train_loss = train_loss_sum / max(1, n_train_seen)
        val_loss = val_loss_sum / max(1, n_val_seen)
        val_f1 = compute_macro_f1(y_val, np.argmax(val_logits_ep, axis=1))
        ep_secs = time.perf_counter() - ep_start

        epoch_history.append(
            {
                "epoch": float(ep),
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_macro_f1": float(val_f1),
                "seconds": float(ep_secs),
            }
        )
        print(
            f"  [M2 {model_name} on {device.type}] Epoch {ep}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_macro_f1={val_f1:.4f} | {ep_secs:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = ep
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_val_logits = val_logits_ep

    assert best_state is not None and best_val_logits is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    temp, nll_before, nll_after = fit_temperature_scaling(best_val_logits, y_val)
    val_macro_f1_best = compute_macro_f1(y_val, np.argmax(best_val_logits, axis=1))
    total_secs = time.perf_counter() - t0

    wrapped = BertSentimentModel(
        model=model,
        tokenizer=tokenizer,
        device=device,
        model_name=model_name,
        max_length=max_length,
        temperature=temp,
        best_epoch=best_epoch,
        best_val_loss=float(best_val_loss),
        val_macro_f1=float(val_macro_f1_best),
        val_nll_before_ts=float(nll_before),
        val_nll_after_ts=float(nll_after),
        epoch_history=epoch_history,
        train_seconds=float(total_secs),
        seed=seed,
    )
    if checkpoint_path is not None:
        wrapped.save_checkpoint(checkpoint_path)
    return wrapped


def summarize_m2_model(model: BertSentimentModel) -> dict[str, Any]:
    """Return JSON-serializable summary of M2 fine-tuning and temperature scaling."""
    return {
        "model_name": f"M2_{model.model_name}",
        "hf_backbone": model.model_name,
        "training_loop": "plain_pytorch",
        "device": model.device.type,
        "mps_determinism_note": (
            "Seeds fixed (Python/NumPy/PyTorch/MPS); Apple Silicon MPS kernels may not be "
            "bit-for-bit deterministic across OS/driver runs."
            if model.device.type == "mps"
            else "CPU/CUDA run with fixed seeds."
        ),
        "seed": model.seed,
        "max_length": model.max_length,
        "best_epoch": model.best_epoch,
        "best_val_loss": model.best_val_loss,
        "val_macro_f1": model.val_macro_f1,
        "temperature_T": model.temperature,
        "val_nll_before_ts": model.val_nll_before_ts,
        "val_nll_after_ts": model.val_nll_after_ts,
        "train_seconds": round(model.train_seconds, 2),
        "epoch_history": model.epoch_history,
    }

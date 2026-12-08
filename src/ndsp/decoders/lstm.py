"""Compact causal LSTM comparison using only saved inputs from the ridge study."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from html import escape
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from ..cache import session_lock
from ..recovery import checkpoint, commit, read, recover


@dataclass(frozen=True)
class LSTMOptions:
    hidden: int = 64
    batch: int = 128
    epochs: int = 40
    patience: int = 5
    learning_rate: float = 0.001
    seeds: tuple = (11, 23, 47)
    device: str = "auto"


def parent(method):
    """Compare a hybrid to its original feature stream, all other methods to Raw."""
    return method.split(" · ", 1)[0] if " · " in method else "Raw"


def canonical(method):
    # Both controls are verified against Raw during the waveform run.
    return "Raw" if method in ("DEFLATE", "TC + SBP") else method


def sequences(path, method, cfg, targets, sizes):
    """Create exactly the same causal endpoints as evaluation.designs, split by split."""
    x = read(checkpoint(path / "inputs", canonical(method)))["x"]
    if len(x) != sum(sizes):
        raise ValueError("Saved feature length and split sizes differ")
    parts = [v[cfg.warmup_bins :] for v in np.split(x, np.cumsum(sizes)[:-1])]
    mean = parts[0].mean(0, dtype=np.float64)
    scale = parts[0].std(0, dtype=np.float64)
    scale[scale < 1e-8] = 1.0
    result = []
    for values, y in zip(parts, targets, strict=True):
        normalized = ((values - mean) / scale).astype("f4")
        windows = np.lib.stride_tricks.sliding_window_view(normalized, cfg.history_bins, axis=0)
        windows = np.ascontiguousarray(windows.transpose(0, 2, 1))
        if len(windows) != len(y):
            raise ValueError("LSTM endpoints differ from ridge targets")
        result.append(windows)
    return result


def fit(torch, inputs, targets, options, device, seed, report, resume):
    """Early-stop on validation velocity R². Score the test sequence once."""
    torch.manual_seed(seed)
    nn = torch.nn
    center = targets[0].mean(0)
    scale = np.maximum(targets[0].std(0), 1e-8)
    x = [torch.as_tensor(v, device=device) for v in inputs]
    y = torch.as_tensor((targets[0] - center) / scale, dtype=torch.float32, device=device)
    recurrent = nn.LSTM(x[0].shape[-1], options.hidden, batch_first=True).to(device)
    output = nn.Linear(options.hidden, 2).to(device)
    model = nn.ModuleList([recurrent, output])
    optimizer = torch.optim.Adam(model.parameters(), lr=options.learning_rate)

    def predict(batch):
        # The hidden state starts at zero for every window. No information from future bins.
        return output(recurrent(batch)[0][:, -1])

    @torch.no_grad()
    def evaluate(values):
        model.eval()
        pred = torch.cat([predict(chunk) for chunk in values.split(options.batch)])
        return pred.cpu().numpy() * scale + center

    best = -np.inf
    history = []
    best_epoch = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, weights = state["history"], state["best_weights"]
        best, best_epoch = max(history), int(np.argmax(history)) + 1
        torch.set_rng_state(state["cpu_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
    for epoch in range(len(history) + 1, options.epochs + 1):
        if history and len(history) - best_epoch >= options.patience:
            break
        model.train()
        for indices in torch.randperm(len(y), device=device).split(options.batch):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(predict(x[0][indices]), y[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        score = float(r2_score(targets[1], evaluate(x[1])))
        if not np.isfinite(score):
            raise ValueError("Nonfinite LSTM validation score")
        history.append(score)
        if score > best:
            best, best_epoch = score, epoch
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        # Replace only after serialization succeeds. An interruption retains the last full epoch.
        temporary = resume.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "best_weights": weights,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
            },
            temporary,
        )
        temporary.replace(resume)
        report(epoch, best)
        if epoch - best_epoch >= options.patience:
            break
    model.load_state_dict(weights)
    prediction = evaluate(x[2])
    xy = r2_score(targets[2], prediction, multioutput="raw_values")
    return {
        "validation_r2": best,
        "test_r2": float(xy.mean()),
        "test_r2_x": float(xy[0]),
        "test_r2_y": float(xy[1]),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
    }, {"prediction": prediction, "validation_curve": np.asarray(history)}


def run_lstm(paths, scores, cfg, options, out):
    from IPython.display import HTML, display

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Install the project PyTorch dependency and restart the NDSP kernel."
        ) from exc
    if (
        not options.seeds
        or len(set(options.seeds)) != len(options.seeds)
        or min(options.hidden, options.batch, options.epochs, options.patience) < 1
        or options.learning_rate <= 0
        or options.device not in ("auto", "cpu", "cuda")
    ):
        raise ValueError("Check the LSTM dimensions, seeds, optimizer and device")
    device = options.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select auto or cpu.")
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    methods = scores.method.unique().tolist()
    settings = {
        "options": asdict(options),
        "device": device,
        "hardware": hardware,
        "torch": str(torch.__version__),
        "methods": methods,
        "history_frames": cfg.history_bins,
    }
    out = Path(out)
    (out / "lstm_plan.json").write_text(json.dumps(settings, indent=2), encoding="utf8")
    # The parent session key already includes the recording, pipeline code and DSP settings.
    signature = {"options": asdict(options), "device": device, "torch": str(torch.__version__)}
    signature["options"].pop("seeds")
    signature["options"].pop("device")
    signature["source"] = sha256(Path(__file__).read_bytes()).hexdigest()
    key = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    total = sum(len(set(map(canonical, g.method))) for _, g in scores.groupby("session")) * len(
        options.seeds
    )
    done = 0
    rows = []
    progress = display(HTML("Preparing LSTM inputs…"), display_id=True)
    started = perf_counter()
    for session, path in paths.items():
        path = Path(path)
        folder = path / "lstm" / key
        folder.mkdir(parents=True, exist_ok=True)
        sizes = json.loads((path / "settings.json").read_text(encoding="utf8"))["bins_per_split"]
        with np.load(path / "traces.npz", allow_pickle=False) as archive:
            targets = [archive[k] for k in ("target_train", "target_validation", "observed")]
        methods = scores.loc[scores.session == session, "method"].tolist()
        for method in dict.fromkeys(map(canonical, methods)):
            inputs = None
            for seed in options.seeds:
                label = f"{method}|{seed}"

                def report(epoch, best, session=session, method=method, seed=seed, done=done):
                    message = escape(f"{hardware} · {session} · {method} · seed {seed}")
                    progress.update(
                        HTML(
                            f"{message}<br><progress value='{done}' max='{total}'></progress> "
                            f"{done}/{total} · epoch {epoch}/{options.epochs} · best validation R² {best:.3f}"
                        )
                    )

                with session_lock(checkpoint(folder, label).with_suffix(".lock")):
                    resume = checkpoint(folder, label).with_suffix(".pt")
                    cached = recover(folder, label)
                    prediction_file = str(checkpoint(folder, label))
                    if cached is None:
                        if inputs is None:
                            inputs = sequences(path, method, cfg, targets, sizes)
                        start = perf_counter()
                        row, arrays = fit(
                            torch, inputs, targets, options, device, seed, report, resume
                        )
                        row.update(seed=seed, wall_s=perf_counter() - start)
                        commit(folder, label, row, arrays)
                    else:
                        row, _ = cached
                    resume.unlink(missing_ok=True)
                for alias in methods:
                    if canonical(alias) == method:
                        rows.append(
                            dict(
                                row,
                                session=session,
                                method=alias,
                                input_method=method,
                                checkpoint=prediction_file,
                            )
                        )
                done += 1
    results = pd.DataFrame(rows)
    results.to_csv(out / "lstm_seeds.csv", index=False)
    progress.update(
        HTML(
            f"<progress value='{total}' max='{total}'></progress> "
            f"{total}/{total} complete · {escape(hardware)} · {perf_counter() - started:.1f} s including cache reads"
        )
    )
    return results

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

if __package__:
    from .dataset_vn import build_vn_dataset
else:
    from dataset_vn import build_vn_dataset


def create_yolo(weights: str | Path):
    """Instantiate an Ultralytics YOLO model (isolated for unit-test mocking)."""
    from ultralytics import YOLO

    return YOLO(str(weights))


def _extract_metrics(train_result: Any) -> dict[str, Any]:
    raw = None
    if isinstance(train_result, dict):
        raw = train_result
    elif hasattr(train_result, "results_dict") and isinstance(
        train_result.results_dict, dict
    ):
        raw = train_result.results_dict
    if not raw:
        return {}

    metrics: dict[str, Any] = {}
    for key, val in raw.items():
        if isinstance(val, (int, float, str, bool)) or val is None:
            metrics[str(key)] = val
        elif hasattr(val, "item"):
            metrics[str(key)] = float(val.item())
        else:
            metrics[str(key)] = str(val)
    return metrics


def _find_trained_weights(
    project_dir: Path,
    train_result: Any,
    model: Any,
) -> Path | None:
    search_dirs: list[Path] = []
    for owner in (train_result, getattr(model, "trainer", None)):
        save_dir = getattr(owner, "save_dir", None)
        if isinstance(save_dir, (str, Path)) and str(save_dir).strip():
            search_dirs.append(Path(save_dir))
    search_dirs.append(project_dir / "vn_finetune")

    for run_dir in search_dirs:
        for fname in ("best.pt", "last.pt"):
            candidate = run_dir / "weights" / fname
            if candidate.is_file():
                return candidate
    return None


def train_yolo_vn(
    data_yaml: str | Path,
    base_weights: str | Path,
    out_weights_path: str | Path,
    epochs: int = 3,
    imgsz: int = 512,
    batch: int = 4,
    device: str | int = "cpu",
    freeze: int = 10,
    lr0: float = 0.0004,
    workers: int = 0,
) -> dict[str, Any]:
    """Fine-tune YOLO on the Vietnamese traffic dataset and export weights + metrics."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be an integer >= 1.")
    if (
        isinstance(imgsz, bool)
        or not isinstance(imgsz, int)
        or imgsz < 32
        or imgsz % 32 != 0
    ):
        raise ValueError("imgsz must be an integer >= 32 and a multiple of 32.")
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        raise ValueError("batch must be an integer >= 1.")
    if isinstance(freeze, bool) or not isinstance(freeze, int) or freeze < 0:
        raise ValueError("freeze must be an integer >= 0.")
    if isinstance(lr0, bool) or not isinstance(lr0, (int, float)) or lr0 <= 0:
        raise ValueError("lr0 must be a positive number.")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ValueError("workers must be an integer >= 0.")

    out_weights = Path(out_weights_path)
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    project_dir = out_weights.parent / "runs"

    model = create_yolo(base_weights)
    train_result = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        freeze=freeze,
        lr0=lr0,
        workers=workers,
        project=str(project_dir),
        name="vn_finetune",
        exist_ok=True,
        plots=False,
        verbose=False,
    )

    trained_weights = _find_trained_weights(project_dir, train_result, model)
    if trained_weights is not None:
        shutil.copy2(trained_weights, out_weights)
    else:
        model.save(str(out_weights))

    metrics_dict = _extract_metrics(train_result)
    summary = {
        "weights_path": str(out_weights),
        "epochs": epochs,
        "imgsz": imgsz,
        "metrics": metrics_dict,
    }
    metrics_path = out_weights.parent / "training_metrics.json"
    metrics_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    module_dir = Path(__file__).resolve().parent
    repo_root = module_dir.parents[1]
    default_video_dir = repo_root.parent / "T06_Nop_kem_minh_chung" / "T06" / "data"
    default_windows = repo_root / "data" / "windows.json"
    default_out_dir = module_dir / ".local" / "vn_dataset"
    default_out_weights = module_dir / ".local" / "weights" / "yolo26n_vn.pt"

    parser = argparse.ArgumentParser(
        description="Build anti-leakage VN traffic dataset and fine-tune YOLO."
    )
    parser.add_argument("--video-dir", type=str, default=str(default_video_dir))
    parser.add_argument("--windows", type=str, default=str(default_windows))
    parser.add_argument("--teacher", type=str, default="yolo26s.pt")
    parser.add_argument("--base", type=str, default="yolo26n.pt")
    parser.add_argument("--out-dir", type=str, default=str(default_out_dir))
    parser.add_argument("--out-weights", type=str, default=str(default_out_weights))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--lr0", type=float, default=0.0004)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--conf-thresh", type=float, default=0.28)
    args = parser.parse_args()

    ds_stats = build_vn_dataset(
        video_dir=args.video_dir,
        out_dir=args.out_dir,
        teacher_weights=args.teacher,
        windows_path=args.windows,
        max_frames_per_video=args.max_frames,
        conf_thresh=args.conf_thresh,
    )
    train_stats = train_yolo_vn(
        data_yaml=ds_stats["yaml_path"],
        base_weights=args.base,
        out_weights_path=args.out_weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        freeze=args.freeze,
        lr0=args.lr0,
        workers=args.workers,
    )
    print(
        json.dumps(
            {"dataset": ds_stats, "training": train_stats},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

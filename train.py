import argparse
import os
import shutil
from pathlib import Path


DEFAULT_NAMES = ["dress", "pants", "shirt", "short", "skirt", "sweater", "tshirt"]


def clear_proxy_env():
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ[key] = ""


def prepare_ultralytics_env():
    config_dir = Path(__file__).resolve().parent / ".ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))


def existing_dir(path_value, root):
    if not path_value:
        return None
    path = Path(str(path_value).strip().strip("\"'"))
    if not path.is_absolute():
        path = root / path
    return path if path.exists() else None


def read_yaml_config(yaml_path):
    import yaml

    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            with open(yaml_path, "r", encoding=encoding) as f:
                return yaml.safe_load(f) or {}
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f"读取 data.yaml 编码失败: {last_error}")


def autofix_dataset_yaml(data_yaml):
    """Create a clean YOLO data.yaml before training.

    Some exported Roboflow YAML files contain absolute paths from another machine
    or mojibake Chinese paths. The dataset folder itself is usually correct, so
    we rebuild train/val/test from the selected data.yaml parent directory.
    """
    import yaml

    source = Path(data_yaml).resolve()
    if not source.exists():
        raise FileNotFoundError(f"找不到 data.yaml: {source}")

    dataset_root = source.parent
    config = read_yaml_config(source)
    fixed = dict(config)

    preferred = {
        "train": dataset_root / "train" / "images",
        "val": dataset_root / "valid" / "images",
        "test": dataset_root / "test" / "images",
    }

    changed = False
    for key, preferred_path in preferred.items():
        current = existing_dir(config.get(key, ""), dataset_root)
        if preferred_path.exists():
            fixed[key] = str(preferred_path).replace("\\", "/")
            changed = changed or current != preferred_path
        elif current:
            fixed[key] = str(current).replace("\\", "/")

    if "names" not in fixed or not fixed["names"]:
        fixed["names"] = DEFAULT_NAMES
        changed = True

    if isinstance(fixed["names"], (list, dict)):
        fixed["nc"] = len(fixed["names"])

    for key in ("train", "val"):
        if key not in fixed or not existing_dir(fixed[key], dataset_root):
            raise FileNotFoundError(f"data.yaml 中的 {key} 图片目录无效: {fixed.get(key, '')}")

    output_dir = Path(__file__).resolve().parent / "generated_datasets"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{source.stem}_autofix.yaml"
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(fixed, f, allow_unicode=True, sort_keys=False)

    if changed:
        print(f">> [Python] 已自动修复 data.yaml 路径: {output_path}", flush=True)
    else:
        print(f">> [Python] 已生成训练用 data.yaml: {output_path}", flush=True)
    print(f"QT_DATA_YAML:{output_path}", flush=True)
    return str(output_path)


def cleanup_label_caches(data_yaml):
    config = read_yaml_config(Path(data_yaml))
    root = Path(data_yaml).resolve().parent
    removed = []

    for key in ("train", "val", "test"):
        image_dir = existing_dir(config.get(key, ""), root)
        if not image_dir:
            continue
        labels_dir = image_dir.parent / "labels"
        cache_path = labels_dir.with_suffix(".cache")
        if cache_path.exists():
            try:
                os.chmod(cache_path, 0o666)
                cache_path.unlink()
                removed.append(str(cache_path))
            except PermissionError as exc:
                raise PermissionError(
                    f"无法清理数据集缓存文件: {cache_path}。"
                    "请关闭正在占用数据集的程序，或把数据集移动到可写目录后重试。"
                ) from exc

    if removed:
        print(f">> [Python] 已清理旧标签缓存: {len(removed)} 个", flush=True)


def is_valid_model_file(path):
    path = Path(path)
    return path.exists() and path.is_file() and path.stat().st_size > 5 * 1024 * 1024


def resolve_model_path(model_arg):
    model_text = model_arg.strip().strip("\"'")
    model = Path(model_text)
    if model.is_absolute() and is_valid_model_file(model):
        return str(model)

    script_dir = Path(__file__).resolve().parent
    candidates = []
    if model.is_absolute():
        candidates.append(model)
    else:
        candidates.extend([Path.cwd() / model, script_dir / model])
        candidates.extend(script_dir.parent.glob(f"*/{model.name}"))
        project_build_dir = script_dir.parent.parent / "build"
        if project_build_dir.exists():
            candidates.extend(project_build_dir.glob(f"*/{model.name}"))

    for candidate in candidates:
        if is_valid_model_file(candidate):
            local_model = Path.cwd() / model.name
            if not model.is_absolute() and local_model.exists() and not is_valid_model_file(local_model):
                shutil.copy2(candidate, local_model)
                print(f">> [Python] 已用完整基础模型替换未下载完整的文件: {local_model}", flush=True)
                return str(local_model)
            print(f">> [Python] 使用本地基础模型: {candidate}", flush=True)
            return str(candidate)

    bad_candidates = [str(p) for p in candidates if p.exists()]
    if bad_candidates:
        raise FileNotFoundError("基础模型文件不完整，请删除后重新下载或选择有效 .pt: " + "; ".join(bad_candidates))
    return model_text


def main():
    clear_proxy_env()
    prepare_ultralytics_env()
    from ultralytics import YOLO

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--optimizer", type=str, default="auto")
    args = parser.parse_args()

    args.data = autofix_dataset_yaml(args.data)
    cleanup_label_caches(args.data)
    args.model = resolve_model_path(args.model)

    print(f">> [Python] 数据集: {args.data}", flush=True)
    print(f">> [Python] Epochs: {args.epochs}, Batch: {args.batch}", flush=True)
    print(f">> [Python] ImgSz: {args.imgsz}, Device: {args.device}, LR0: {args.lr0}, Optimizer: {args.optimizer}", flush=True)
    print(f">> [Python] 加载基础模型: {args.model}", flush=True)

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=args.device,
        batch=args.batch,
        lr0=args.lr0,
        optimizer=args.optimizer,
        workers=0,
        project="runs/train",
        name="clothes_det",
    )

    save_dir = getattr(results, "save_dir", "runs/train/clothes_det")
    print(f">> [Python] 训练完成，结果目录: {save_dir}", flush=True)
    print(f"QT_TRAIN_MODEL:{save_dir}/weights/best.pt", flush=True)


if __name__ == "__main__":
    main()

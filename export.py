import argparse
import os
import traceback
from pathlib import Path


def clear_proxy_env():
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ[key] = ""


def prepare_ultralytics_env():
    config_dir = Path(__file__).resolve().parent / ".ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))


def main():
    clear_proxy_env()
    prepare_ultralytics_env()
    from ultralytics import YOLO

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--calib-limit", type=int, default=32)
    args = parser.parse_args()

    precision = "INT8" if args.int8 else "FP32"
    print(f">> [Python] 加载模型: {args.weights}", flush=True)
    print(f">> [Python] 导出格式: ONNX, 精度: {precision}", flush=True)

    try:
        model = YOLO(args.weights)
        export_path = model.export(
            format="onnx",
            simplify=True,
            imgsz=args.imgsz,
        )

        if args.int8:
            print(
                ">> [Python] 当前 Ultralytics 不支持 ONNX 直接 int8 参数，开始执行 ONNX Runtime 静态 QDQ 量化...",
                flush=True,
            )
            export_path = quantize_onnx_static(export_path, args.data, args.imgsz, args.calib_limit)
    except Exception:
        print("QT_ERROR:模型量化导出失败", flush=True)
        print(traceback.format_exc(), flush=True)
        raise

    print(f">> [Python] 量化/导出完成，模型已保存至: {export_path}", flush=True)
    print(f"QT_QUANT_MODEL:{export_path}", flush=True)


def quantize_onnx_static(onnx_path, data_yaml, imgsz, calib_limit):
    try:
        from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    except ImportError as exc:
        raise RuntimeError(
            "未安装 onnxruntime 量化组件，无法生成 INT8 ONNX。"
            "请在当前 Python 环境安装 onnxruntime 后重试。"
        ) from exc

    source_path = Path(onnx_path)
    output_path = source_path.with_name(source_path.stem + "_int8.onnx")
    reader = YoloCalibrationDataReader(str(source_path), data_yaml, imgsz, calib_limit)
    quantize_static(
        model_input=str(source_path),
        model_output=str(output_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
    )
    print(f">> [Python] INT8 静态 QDQ 量化完成: {output_path}", flush=True)
    return str(output_path)


class YoloCalibrationDataReader:
    def __init__(self, onnx_path, data_yaml, imgsz, limit):
        import cv2
        import numpy as np
        import onnxruntime as ort

        self.cv2 = cv2
        self.np = np
        self.imgsz = imgsz
        self.image_paths = collect_calibration_images(data_yaml, limit)
        if not self.image_paths:
            raise RuntimeError("没有找到用于 INT8 校准的图片，请检查 data.yaml 中的 train/val 路径。")

        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = session.get_inputs()[0].name
        self.index = 0
        print(f">> [Python] INT8 校准图片数量: {len(self.image_paths)}", flush=True)

    def get_next(self):
        if self.index >= len(self.image_paths):
            return None

        image_path = self.image_paths[self.index]
        self.index += 1
        image = self.cv2.imread(str(image_path))
        if image is None:
            return self.get_next()

        tensor = preprocess_image(image, self.imgsz, self.cv2, self.np)
        return {self.input_name: tensor}


def collect_calibration_images(data_yaml, limit):
    import yaml

    yaml_path = Path(data_yaml).expanduser().resolve()
    if not yaml_path.exists():
        raise RuntimeError(f"找不到 data.yaml: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    dataset_root = Path(config.get("path", yaml_path.parent))
    if not dataset_root.is_absolute():
        dataset_root = (yaml_path.parent / dataset_root).resolve()

    image_paths = []
    for key in ("val", "valid", "train", "test"):
        image_paths.extend(resolve_image_entries(config.get(key), dataset_root, yaml_path.parent))
        if len(image_paths) >= limit:
            break

    if not image_paths:
        image_paths.extend(discover_common_image_dirs(dataset_root, yaml_path.parent))

    if not image_paths:
        image_paths.extend(discover_images_recursively(dataset_root))

    unique_paths = []
    seen = set()
    for path in image_paths:
        resolved = Path(path).resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_paths.append(resolved)

    print(f">> [Python] INT8 calibration dataset root: {dataset_root}", flush=True)
    print(f">> [Python] INT8 calibration images found: {len(unique_paths)}", flush=True)
    return unique_paths[:limit]


def resolve_image_entries(entry, dataset_root, yaml_dir):
    if not entry:
        return []

    if isinstance(entry, dict):
        paths = []
        for value in entry.values():
            paths.extend(resolve_image_entries(value, dataset_root, yaml_dir))
        return paths

    if isinstance(entry, (list, tuple)):
        paths = []
        for item in entry:
            paths.extend(resolve_image_entries(item, dataset_root, yaml_dir))
        return paths

    entry_text = str(entry).strip().strip("\"'")
    if not entry_text:
        return []

    entry_path = Path(entry_text)
    if not entry_path.is_absolute():
        root_candidate = (dataset_root / entry_path).resolve()
        yaml_candidate = (yaml_dir / entry_path).resolve()
        entry_path = root_candidate if root_candidate.exists() else yaml_candidate

    if any(char in str(entry_path) for char in ("*", "?", "[")):
        return sorted(entry_path.parent.glob(entry_path.name))

    if entry_path.is_file() and entry_path.suffix.lower() == ".txt":
        paths = []
        with open(entry_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    paths.extend(resolve_image_entries(line, entry_path.parent, yaml_dir))
        return paths

    if entry_path.is_file() and entry_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        return [entry_path]

    if entry_path.is_dir():
        paths = []
        for suffix in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            paths.extend(entry_path.rglob(suffix))
        return sorted(paths)

    return []


def discover_common_image_dirs(dataset_root, yaml_dir):
    paths = []
    roots = []
    for root in (dataset_root, yaml_dir):
        root = Path(root).resolve()
        if root.exists() and root not in roots:
            roots.append(root)

    common_dirs = (
        "images",
        "train/images",
        "valid/images",
        "val/images",
        "test/images",
        "train",
        "valid",
        "val",
        "test",
    )

    for root in roots:
        for relative in common_dirs:
            candidate = root / relative
            if candidate.is_dir():
                paths.extend(resolve_image_entries(candidate, root, root))

    return paths


def discover_images_recursively(dataset_root):
    root = Path(dataset_root).resolve()
    if not root.exists() or root.parent == root:
        return []

    paths = []
    for suffix in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        paths.extend(root.rglob(suffix))
    return sorted(paths)


def preprocess_image(image, imgsz, cv2, np):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top = (imgsz - new_h) // 2
    left = (imgsz - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized

    tensor = canvas.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    return np.expand_dims(tensor, axis=0)


if __name__ == "__main__":
    main()

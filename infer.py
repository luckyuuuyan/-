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
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--conf", type=float, default=0.45)
    args = parser.parse_args()

    suffix = Path(args.weights).suffix.lower()
    print(f">> [Python] 加载推理模型: {args.weights}", flush=True)
    print(f">> [Python] 推理图片: {args.source}", flush=True)
    if suffix == ".onnx":
        print(">> [Python] 当前模型格式: ONNX，后端通常为 ONNX Runtime", flush=True)
    elif suffix == ".pt":
        print(">> [Python] 当前模型格式: PyTorch YOLO 权重", flush=True)
    else:
        print(f">> [Python] 当前模型格式: {suffix}", flush=True)

    try:
        model = YOLO(args.weights)
        model_names = getattr(model, "names", {}) or {}
        if isinstance(model_names, dict):
            ordered_names = [model_names[key] for key in sorted(model_names)]
        else:
            ordered_names = list(model_names)
        if ordered_names:
            print("QT_NAMES:" + "|".join(str(name) for name in ordered_names), flush=True)
        results = model(args.source, conf=args.conf, verbose=False)
    except Exception:
        print("QT_ERROR:模型推理失败", flush=True)
        print(traceback.format_exc(), flush=True)
        raise

    total = 0
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            width, height = x2 - x1, y2 - y1
            cls_id = int(box.cls[0].item())
            conf = box.conf[0].item()
            class_name = str(model_names.get(cls_id, cls_id) if isinstance(model_names, dict)
                             else (model_names[cls_id] if cls_id < len(model_names) else cls_id))
            print(
                f"QT_BOX:{x1:.1f},{y1:.1f},{width:.1f},{height:.1f},{cls_id},{conf:.2f},{class_name}",
                flush=True,
            )
            total += 1

    print(f">> [推理结束] 共检测到 {total} 个目标，坐标回传完毕。", flush=True)


if __name__ == "__main__":
    main()

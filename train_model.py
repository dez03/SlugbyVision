"""
Train YOLOv8 on the labeled rugby player dataset produced by
preprocessing/organize_dataset.py.
"""

from ultralytics import YOLO


def train_model(data_yaml, epochs=50, imgsz=640, batch=4, base_weights="yolov8n.pt"):
    """
    Fine-tune a pretrained YOLOv8 checkpoint on the rugby player dataset.

    Args:
        data_yaml : Path to the dataset's data.yaml (from organize_dataset.py).
        epochs : Number of training epochs.
        imgsz : Training image size.
        batch : Batch size.
        base_weights : Pretrained checkpoint to fine-tune from.
    """
    print("=" * 50)
    print("SLUGBY VISION - TRAINING STARTING...")
    print("=" * 50)

    model = YOLO(base_weights)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name="slugby_vision_test",
    )

    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print(f"Best weights: {model.trainer.best}")
    print("=" * 50)

    return results


if __name__ == "__main__":
    DATA_YAML = "datasets/slugby_vision_test/data.yaml"
    train_model(DATA_YAML, epochs=50, imgsz=640, batch=4)

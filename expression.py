
import argparse
import time
from ultralytics import YOLO
import cv2
import numpy as np
import os

def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 realtime inference for facial emotion")
    p.add_argument("--weights", type=str, required=True, help="Path to best.pt or .pt model")
    p.add_argument("--source", type=str, default="0", help="Video source: 0 (webcam) or path to video file or RTSP")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    p.add_argument("--device", type=str, default=None, help="Device, e.g. '0' or 'cpu' or 'cuda:0' (let model auto-select if omitted)")
    p.add_argument("--save-dir", type=str, default="captures", help="Where to save frames when pressing 's'")
    return p.parse_args()

def main():
    args = parse_args()

    # Resolve source: webcam index if numeric string
    src = args.source
    if src.isdigit():
        src = int(src)

    # Load model
    model = YOLO(args.weights)  # will auto-use GPU if available
    if args.device is not None:
        # ultralytics lets you pass device as part of kwargs for .predict but model will use available device automatically.
        # If you want to force device: use model = YOLO(args.weights); model.to(args.device)
        try:
            model.to(args.device)
        except Exception:
            pass

    # class names (map index -> label)
    names = model.names if hasattr(model, "names") else None
    if names is None:
        names = {0: "class0"}  # fallback

    # Open source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("ERROR: cannot open source:", src)
        return

    os.makedirs(args.save_dir, exist_ok=True)

    fps_avg = 0.0
    frame_count = 0
    t0 = time.time()

    print("Starting inference. Press 'q' to quit, 's' to save a frame.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of stream / failed to read frame")
            break

        # Run YOLO inference on the frame (returns a Results object list)
        # Using model(frame) is synchronous and returns results for that frame.
        results = model(frame, conf=args.conf, iou=args.iou, verbose=False)

        # results is a list; take first
        r = results[0]

        # Boxes: r.boxes.xyxy (xyxy), r.boxes.cls (tensor), r.boxes.conf
        if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes.xyxy.cpu().numpy()  # shape (N,4)
            classes = r.boxes.cls.cpu().numpy().astype(int) if r.boxes.cls is not None else np.zeros(len(boxes), dtype=int)
            confs = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else np.ones(len(boxes))

            for (x1, y1, x2, y2), cls, conf in zip(boxes, classes, confs):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                label = names.get(int(cls), str(cls))
                txt = f"{label} {conf:.2f}"

                # box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (10, 200, 10), 2)

                # label background
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), (10, 200, 10), -1)
                # label text
                cv2.putText(frame, txt, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

        # FPS calc
        frame_count += 1
        now = time.time()
        elapsed = now - t0
        fps_avg = frame_count / elapsed if elapsed > 0 else 0.0
        cv2.putText(frame, f"FPS: {fps_avg:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 20, 20), 2)

        # Show
        cv2.imshow("YOLOv8 Emotion Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            # save
            save_path = os.path.join(args.save_dir, f"frame_{int(time.time())}.jpg")
            cv2.imwrite(save_path, frame)
            print("Saved", save_path)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

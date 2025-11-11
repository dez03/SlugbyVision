"""
Developed on MacOS

Rugby Player Detection Script
This script processes images to detect rugby players using a pre-trained object detection model.
"""

from ultralytics import YOLO
import cv2 as cv
import matplotlib.pyplot as plt

def process_rugby_video(INPUT_VIDEO_PATH, OUTPUT_VIDEO_PATH='detected_output.mp4'):
    """
    Detect players in video and save with bounding boxes

    Args:
        INPUT_VIDEO_PATH : Path to the input video file.
        OUTPUT_VIDEO_PATH : Path to save the output video with detections.
    """
    print("=" * 50)
    print("SLUGBY VISION STARTING...")
    print("=" * 50)

    # loading YOLOv8 model
    print("\n1. Loading YOLOv8 model...")
    try:
        model = YOLO("yolov8n.pt")
        print("Model loaded successfully.")
    except:
        print("Failed to load model")  # Using a pre-trained YOLOv8n model
    

    # Open the input video
    print(f"\n2. Opening video: {INPUT_VIDEO_PATH}")
    cap = cv.VideoCapture(INPUT_VIDEO_PATH)

    if not cap.isOpened():
        raise ValueError(f"Couldn't open video: {INPUT_VIDEO_PATH}")
    
    # Get video properties
    fps = int(cap.get(cv.CAP_PROP_FPS))
    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH)) 
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))

    print(f"    Video Info:")
    print(f"    - Resolution: {width}x{height}")
    print(f"    - FPS: {fps}")
    print(f"    - Total Frames: {total_frames}")
    print(f"    - Duration: {total_frames/fps:.1f} seconds")

    # creating video writer for the output 
    print(f"\n3. Setting up video writer for output: {OUTPUT_VIDEO_PATH}")
    fourcc = cv.VideoWriter_fourcc(*'mp4v')
    out = cv.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

    # processing each frame
    print("\n4. Processing video frames for player detection...")
    frame_count = 0
    total_detections = 0

    try: 
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1

            # detect players in the frame
            # classes=[0] = only detect "person" class
            # verbose=False = don't spam the console
            results = model(frame, classes=[0], verbose=False)

            # count detections in this frame
            num_detections = len(results[0].boxes)
            total_detections += num_detections

            # render bounding boxes on the frame and save
            annotated_frame = results[0].plot()
            out.write(annotated_frame)

            # progress update every 30 frames (~1 second at 30 FPS)
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                avg_players = total_detections / frame_count
                print(f"    Frame {frame_count}/{total_frames} ({progress:.1f}%) - Avg {avg_players:.2f} players/frame")

    except KeyboardInterrupt:
        print("\n   Stopped by user.")

    # release resources
    cap.release()
    out.release()

    # summary
    print("\n" + "=" * 50)
    print("SLUGBY VISION SUMMARY")
    print("=" * 50)
    print(f"Total Frames Processed: {frame_count}")
    print(f"Total Players Detected: {total_detections}")
    print(f"Average Players per Frame: {total_detections / frame_count:.2f}")
    print(f"Output video saved to: {OUTPUT_VIDEO_PATH}")
    print("=" * 50 + "\n")

if __name__ == "__main__":
    INPUT_VIDEO_PATH = "data/raw/St.Marys1min.mp4"  # Replace with your input video path
    OUTPUT_VIDEO_PATH = "data/processed/detected_output.mp4"  # Desired output video path
    process_rugby_video(INPUT_VIDEO_PATH, OUTPUT_VIDEO_PATH)




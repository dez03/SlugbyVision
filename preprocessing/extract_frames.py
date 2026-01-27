"""
Developed on Windows 10

Frame extraction script 
"""

import time
import cv2 as cv
import os
import numpy as np
from pathlib import Path

def extract_frames_for_training(input_video, output_frames='frames_to_label', total_frames=200):
    """
    Extract evenly spaced frames from raw rugby game footage for labeling and training

    Args:
        input_video : Path to the input video file, 3 hour 33 min long rugby game footage against St. Mary's
        output_frames : Path to directory containing 200 individual frames from the video
        total_frames : Total number of frames to be extracted
    """

    print("=" * 50)
    print("SLUGBY VISION - FRAME EXTRACTION STARTING...")
    print("=" * 50)

    # starting timer 
    stopwatch_start = time.time()

    # directory for output frames
    output_dir = Path(output_frames)
    output_dir.mkdir(parents=True, exist_ok=True)

    # open input video
    video = cv.VideoCapture(input_video)

    if not video.isOpened():
        raise ValueError(f"Couldn't open video: {input_video}")
    
    # get video properties for summary
    fps = int(video.get(cv.CAP_PROP_FPS))
    total_video_frames = int(video.get(cv.CAP_PROP_FRAME_COUNT))
    duration_seconds = total_video_frames / fps
    duration_minutes = duration_seconds / 60
    width = int(video.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv.CAP_PROP_FRAME_HEIGHT))

    print(f"\nVideo Info:")
    print(f"- Resolution: {width}x{height}")
    print(f"- FPS: {fps}")
    print(f"- Total Frames: {total_video_frames}")
    print(f"- Duration: {duration_minutes:.1f} minutes")
    print(f"\nExtracting {total_frames} evenly spaced frames...")
    print(f"- Approx. 1 frame every {duration_seconds/total_frames:.2f} minutes")

    # interval for even frame extraction
    # linspace is used to generate an array of evenly spaced numbers over a specific interval
    # start, stop (exclusive due to minus 1), num, dtype
    frame_intervals = np.linspace(0, total_video_frames - 1, total_frames, dtype=int)




    # extracted frame counter
    extracted_count = 0
    failed = 0

    print(f"\nStarting frame extraction...")
    for i, frame_idx in enumerate(frame_intervals):
        # set video position to the frame  im extracting
        video.set(cv.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = video.read() # if ret = True, frame was read correctly, if ret = False, there was an error. ret is a boolean value. ret = return value

        if not ret:
            print(f"    [Warning] Failed to read frame at index {frame_idx}")
            failed += 1
            continue

        # calculating timestamp for ideal filenaming
        timestamp_seconds = frame_idx / fps
        timestamp_minutes = int(timestamp_seconds // 60)
        timestamp_seconds_left = int(timestamp_seconds % 60)

        filename = f"frame_{i:04d}_t{timestamp_minutes:02d}m{timestamp_seconds_left:02d}s.jpg"  # this line courtesy of sonnet 4.5 😅
        output_file = output_dir / filename

        cv.imwrite(str(output_file), frame)
        extracted_count += 1

        # progress update every 20 frames
        if (i + 1) % 20 == 0 or (i + 1) == total_frames:
            progress = ((i + 1) / total_frames) * 100
            print(f"    Extracted {i + 1}/{total_frames} frames ({progress:.1f}%)")

    # release resources
    video.release()

    # final summary
    print(f"\n{'='*50}")
    print("FRAME EXTRACTION SUMMARY")
    print(f"\n{'='*50}")
    print(f"Total Frames Extracted: {extracted_count}")
    if failed > 0:
        print(f"Total Failed Extractions: {failed}")
    print(f"Output Directory: {output_dir.absolute()}")
    stopwatch_end = time.time()
    duration = stopwatch_end - stopwatch_start
    print(f"\nFRAME EXTRACTION COMPLETED in {duration:.2f} seconds.")

if __name__ == "__main__":
    input_video = "data/raw/stmarys_raw.mp4" 
    output_frames = "data/frames_to_label"

    extract_frames_for_training(input_video, output_frames, total_frames=200)
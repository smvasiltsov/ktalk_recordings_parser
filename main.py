import argparse
import os
import re
import subprocess
import shutil
import time
from glob import glob
from typing import List, Optional, Tuple
from contextlib import contextmanager

from PIL import Image
import pytesseract


def extract_frames(
    video_path: str,
    frames_dir: str,
    fps: int,
    crop_filter: Optional[str] = None,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
):
    """
    Extracts frames from a video file using ffmpeg.

    Args:
        video_path: Path to the video file.
        frames_dir: Directory to save the extracted frames.
        fps: Frames per second to extract.
        crop_filter: Optional ffmpeg crop filter.
        start_time: Optional start time in seconds.
        end_time: Optional end time in seconds.
    """
    if not shutil.which("ffmpeg"):
        print("ffmpeg not found. Please install ffmpeg and ensure it is in your system's PATH.")
        return

    os.makedirs(frames_dir, exist_ok=True)
    
    # Construct the ffmpeg command
    output_pattern = os.path.join(frames_dir, "name_%06d.jpg")
    vf_parts = [f"fps={fps}"]
    if crop_filter:
        vf_parts.append(crop_filter)
    command = ["ffmpeg", "-y"]
    if start_time is not None:
        command.extend(["-ss", str(start_time)])
    command.extend(["-i", video_path])

    segment_duration = None
    if end_time is not None:
        if start_time is not None:
            duration = end_time - start_time
            if duration > 0:
                segment_duration = duration
        else:
            if end_time > 0:
                segment_duration = end_time
    if segment_duration is not None:
        command.extend(["-t", str(segment_duration)])

    command.extend([
        "-vf", ",".join(vf_parts),
        "-q:v", "2",
        output_pattern
    ])
    
    print("--- Step 1: Extracting frames from video ---")
    print(f"Running command: {' '.join(command)}")
    
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        print("Frames extracted successfully.")
    except subprocess.CalledProcessError as e:
        print(f"Error during frame extraction with ffmpeg:")
        print(f"Stderr: {e.stderr}")
        raise


def normalize_text(text: str) -> str:
    """
    Normalizes the extracted text by trimming whitespace and converting to lowercase.

    Args:
        text: The text to normalize.

    Returns:
        The normalized text.
    """
    return text.strip().lower()


def ocr_frames(frames_path: str) -> List[Tuple[int, str]]:
    """
    Performs OCR on cropped image frames to identify the speaker.
    
    Args:
        frames_path: The path to the directory containing the frames.
        
    Returns:
        A list of tuples, where each tuple contains the frame number and the recognized name.
    """
    timeline = []
    # Use glob to get a sorted list of image files
    files = sorted(glob(os.path.join(frames_path, 'name_*.jpg')))
    
    if not files:
        print(f"No frames found in '{frames_path}'. Please check the directory.")
        return timeline

    for file_path in files:
        try:
            # Extract frame number from the filename
            match = re.search(r'name_(\d{6})\.jpg', os.path.basename(file_path))
            if not match:
                continue
            
            frame_number = int(match.group(1))
            
            # Open the image and perform OCR
            image = Image.open(file_path)
            # PSM 7: Treat the image as a single text line.
            text = pytesseract.image_to_string(image, lang='rus', config='--psm 7')
            
            # Normalize the extracted text
            normalized_name = normalize_text(text)
            
            # Basic error correction can be added here if needed
            # For example:
            # if "ale" in normalized_name: normalized_name = "alex"
            
            if normalized_name:
                timeline.append((frame_number, normalized_name))
                print(f"Frame {frame_number:06d}: Recognized '{normalized_name}'")
            else:
                print(f"Frame {frame_number:06d}: No text recognized")

        except Exception as e:
            print(f"Error processing {os.path.basename(file_path)}: {e}")
            
    return timeline


def ocr_frames_cloud_recording(frames_path: str, tolerance: int = 8, min_area: float = 2000) -> List[Tuple[int, str]]:
    """Определяет спикера на кадрах cloud-recording через find_name."""

    try:
        import cv2
    except ImportError:
        print("opencv-python не установлен. Установите его для режима cloud-recording.")
        return []

    try:
        import find_name
    except ImportError as exc:
        print(f"Не удалось импортировать find_name.py: {exc}")
        return []

    timeline = []
    files = sorted(glob(os.path.join(frames_path, 'name_*.jpg')))

    if not files:
        print(f"No frames found in '{frames_path}'. Please check the directory.")
        return timeline

    for file_path in files:
        match = re.search(r'name_(\d{6})\.jpg', os.path.basename(file_path))
        if not match:
            continue

        frame_number = int(match.group(1))
        image = cv2.imread(file_path)
        if image is None:
            print(f"Frame {frame_number:06d}: failed to load image for OCR")
            continue

        try:
            detected_name = find_name.detect_name_from_frame(image, tolerance=tolerance, min_area=min_area)
        except RuntimeError as exc:
            print(f"Frame {frame_number:06d}: OCR error {exc}")
            continue

        if detected_name:
            normalized_name = normalize_text(detected_name)
        else:
            normalized_name = ""

        if normalized_name:
            timeline.append((frame_number, normalized_name))
            print(f"Frame {frame_number:06d}: Recognized '{normalized_name}'")
        else:
            print(f"Frame {frame_number:06d}: No speaker detected")

    return timeline


from collections import Counter


def smooth_and_merge_timeline(timeline: List[Tuple[int, str]], window_size: int = 5) -> List[Tuple[int, int, str]]:
    """
    Smoothes the timeline using a sliding window and merges consecutive segments.

    Args:
        timeline: The raw timeline from OCR.
        window_size: The size of the sliding window for smoothing.

    Returns:
        A merged timeline with (start_frame, end_frame, speaker_name).
    """
    if not timeline:
        return []

    # --- Smoothing Step --- 
    smoothed_timeline = []
    timeline_dict = dict(timeline)
    all_frames = sorted(timeline_dict.keys())
    min_frame, max_frame = all_frames[0], all_frames[-1]

    for frame_num in range(min_frame, max_frame + 1):
        window = []
        start = frame_num - window_size // 2
        end = frame_num + window_size // 2

        for i in range(start, end + 1):
            # Use the name from the timeline if the frame exists, otherwise it's a gap
            if i in timeline_dict:
                window.append(timeline_dict[i])

        if window:
            # Majority vote for the speaker in the window
            most_common_name = Counter(window).most_common(1)[0][0]
            smoothed_timeline.append((frame_num, most_common_name))

    # --- Merging Step --- 
    if not smoothed_timeline:
        return []

    merged = []
    current_speaker = smoothed_timeline[0][1]
    start_frame = smoothed_timeline[0][0]

    for i in range(1, len(smoothed_timeline)):
        frame_num, speaker = smoothed_timeline[i]
        if speaker != current_speaker:
            merged.append((start_frame, smoothed_timeline[i-1][0], current_speaker))
            current_speaker = speaker
            start_frame = frame_num

    # Add the last segment
    merged.append((start_frame, smoothed_timeline[-1][0], current_speaker))

    return merged


import json


def export_timeline_to_json(speaker_timeline: List[dict], output_path: str):
    """
    Exports the speaker timeline to a JSON file.

    Args:
        speaker_timeline: A list of dicts with "start_time", "end_time", "speaker".
        output_path: The path to the output JSON file.
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(speaker_timeline, f, ensure_ascii=False, indent=4)
    
    print(f"\nVisual timeline successfully exported to {output_path}")


def export_to_simple_txt(final_transcript: List[dict], output_path: str):
    """
    Exports the final diarized transcript to a simple TXT file.

    Args:
        final_transcript: A list of dicts with "start", "end", "speaker", "text".
        output_path: The path to the output TXT file.
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        for segment in final_transcript:
            f.write(f"{segment['speaker']}: {segment['text'].strip()}\n")
            f.write("\n") # Empty line after each speaker's speech
    
    print(f"\nSimple TXT transcript successfully exported to {output_path}")


def resolve_asr_device(preference: Optional[str]) -> Tuple[str, Optional[str]]:
    """Returns the actual device (cuda/cpu) to run ASR on and optional GPU name."""

    pref = (preference or "cpu").lower()
    if pref != "cuda":
        return "cpu", None

    try:
        import torch  # Local import to keep optional dependency
    except ImportError:
        print("PyTorch is not available; falling back to CPU for ASR.")
        return "cpu", None

    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = None
        return "cuda", gpu_name

    print("CUDA was requested but no compatible GPU was detected. Falling back to CPU.")
    return "cpu", None


def transcribe_audio(
    audio_path: str,
    output_path: str,
    asr_engine: str,
    model_size: str,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    time_offset: float = 0.0,
    temp_dir: Optional[str] = None,
    device_preference: str = "cuda",
):
    """
    Transcribes the given audio file using the specified ASR engine and saves the result.

    Args:
        audio_path: Path to the audio file.
        output_path: Path to save the output JSON file.
        asr_engine: The ASR engine to use ("faster-whisper" or "openai-whisper").
        model_size: The size of the Whisper model to use (e.g., "base", "small").
        start_time: Optional start time (seconds) to limit transcription.
        end_time: Optional end time (seconds) to limit transcription.
        time_offset: Offset to add to timestamps to align with original video.
        temp_dir: Directory for temporary clipped audio.
        device_preference: Preferred device to run ASR on ("cuda" or "cpu").
    """
    asr_timeline = []

    clip_requested = start_time is not None or end_time is not None
    segment_path = audio_path
    temp_segment_path = None

    if clip_requested:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Partial transcription requires ffmpeg installed in PATH.")

        clip_dir = temp_dir or os.path.dirname(output_path)
        os.makedirs(clip_dir, exist_ok=True)
        temp_segment_path = os.path.join(clip_dir, "audio_segment.wav")

        segment_duration = None
        if end_time is not None:
            if start_time is not None:
                duration = end_time - start_time
                if duration > 0:
                    segment_duration = duration
            else:
                if end_time > 0:
                    segment_duration = end_time

        command = ["ffmpeg", "-y"]
        if start_time is not None:
            command.extend(["-ss", str(start_time)])
        command.extend(["-i", audio_path])
        if segment_duration is not None:
            command.extend(["-t", str(segment_duration)])
        command.extend([
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            temp_segment_path,
        ])

        print("--- Trimming audio to requested time range ---")
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            segment_path = temp_segment_path
        except subprocess.CalledProcessError as e:
            print("Failed to trim audio with ffmpeg. Stderr:")
            print(e.stderr)
            raise RuntimeError("Unable to trim audio for the requested time range.")


    actual_device, gpu_name = resolve_asr_device(device_preference)
    device_label = "GPU" if actual_device == "cuda" else "CPU"
    if actual_device == "cuda" and gpu_name:
        device_label += f" ({gpu_name})"
    engine_label = asr_engine or "ASR engine"
    print(
        f"ASR device selection: requested '{device_preference}',"
        f" resolved to run {engine_label} on {device_label}."
    )

    if asr_engine == "faster-whisper":
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            print(f"Error importing faster-whisper: {e}")
            print("Please run 'pip install faster-whisper'")
            return
        
        compute_type = "float16" if actual_device == "cuda" else "int8"
        model = WhisperModel(model_size, device=actual_device, compute_type=compute_type)

        print(
            f"Transcribing {segment_path} with faster-whisper model '{model_size}' on {device_label}"
            f" (compute_type={compute_type})... (This may take a while)"
        )
        segments, info = model.transcribe(segment_path, beam_size=5)

        print(f"Detected language '{info.language}' with probability {info.language_probability:.2f}")

        for segment in segments:
            asr_timeline.append({
                "start": round(segment.start + (time_offset if clip_requested else 0.0), 2),
                "end": round(segment.end + (time_offset if clip_requested else 0.0), 2),
                "text": segment.text
            })
            print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")

    elif asr_engine == "openai-whisper":
        try:
            import whisper
        except ImportError as e:
            print(f"Error importing openai-whisper: {e}")
            print("Please run 'pip install openai-whisper'")
            return
        try:
            import torch # Check for torch as it's a major dependency
        except ImportError as e:
            print(f"Error importing PyTorch (required for openai-whisper): {e}")
            print("Please install PyTorch. See https://pytorch.org/get-started/locally/")
            return

        fp16 = actual_device == "cuda"
        print(
            f"OpenAI Whisper will execute on {device_label}."
        )
        print(f"Loading OpenAI Whisper model '{model_size}' on {device_label}... (This may take a while)")
        model = whisper.load_model(model_size, device=actual_device)
        print(f"Transcribing {segment_path} with OpenAI Whisper model '{model_size}' on {device_label}... (This may take a while)")
        result = model.transcribe(segment_path, fp16=fp16)
        
        for segment in result['segments']:
            asr_timeline.append({
                "start": round(segment['start'] + (time_offset if clip_requested else 0.0), 2),
                "end": round(segment['end'] + (time_offset if clip_requested else 0.0), 2),
                "text": segment['text']
            })
            print(f"[{segment['start']:.2f}s -> {segment['end']:.2f}s] {segment['text']}")
        
        # OpenAI Whisper provides language info in result['language']
        print(f"Detected language '{result['language']}'")

    else:
        print(f"Unknown ASR engine: {asr_engine}")
        return

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(asr_timeline, f, ensure_ascii=False, indent=4)

    print(f"\nASR timeline successfully exported to {output_path}")

    if clip_requested and temp_segment_path and os.path.exists(temp_segment_path):
        os.remove(temp_segment_path)


def match_asr_to_speakers(asr_timeline: List[dict], speaker_timeline: List[dict]) -> List[dict]:
    """
    Matches ASR segments to speakers based on maximum temporal overlap.

    Args:
        asr_timeline: List of ASR segments (start, end, text).
        speaker_timeline: List of speaker segments (start_time, end_time, speaker).

    Returns:
        A new list of ASR segments, each with an assigned 'speaker' key.
    """
    diarized_transcript = []

    for asr_segment in asr_timeline:
        asr_start = asr_segment['start']
        asr_end = asr_segment['end']
        assigned_speaker = "UNKNOWN"
        max_overlap = 0.0

        for speaker_segment in speaker_timeline:
            speaker_start = speaker_segment['start_time']
            speaker_end = speaker_segment['end_time']

            overlap_start = max(asr_start, speaker_start)
            overlap_end = min(asr_end, speaker_end)
            
            current_overlap = max(0.0, overlap_end - overlap_start)

            if current_overlap > max_overlap:
                max_overlap = current_overlap
                assigned_speaker = speaker_segment['speaker']
        
        # Assign speaker only if there was a significant overlap
        if max_overlap > 0.1: # Threshold to avoid assigning speaker for tiny overlaps
            asr_segment['speaker'] = assigned_speaker
        else:
            asr_segment['speaker'] = "UNKNOWN" # Or handle as silence/unassigned

        diarized_transcript.append(asr_segment)
    
    return diarized_transcript


def handle_unknown_speakers(diarized_transcript: List[dict]) -> List[dict]:
    """
    Fills in UNKNOWN speaker segments based on their surrounding speakers.

    - If an UNKNOWN is between two identical speakers, it's assigned to them.
    - If it's between two different speakers, it's assigned to the second one.

    Args:
        diarized_transcript: A list of diarized ASR segments.

    Returns:
        The transcript with UNKNOWNs handled.
    """
    # Iterate through the segments, but stop before the last one
    # as we need to look ahead.
    for i in range(1, len(diarized_transcript) - 1):
        current_segment = diarized_transcript[i]

        if current_segment['speaker'] == 'UNKNOWN':
            prev_speaker = diarized_transcript[i - 1]['speaker']
            next_speaker = diarized_transcript[i + 1]['speaker']

            # Ensure we are between two known speakers
            if prev_speaker != 'UNKNOWN' and next_speaker != 'UNKNOWN':
                if prev_speaker == next_speaker:
                    # Case 1: SPEAKER_A, UNKNOWN, SPEAKER_A -> assign to SPEAKER_A
                    current_segment['speaker'] = prev_speaker
                else:
                    # Case 2: SPEAKER_A, UNKNOWN, SPEAKER_B -> assign to SPEAKER_B
                    current_segment['speaker'] = next_speaker
    
    return diarized_transcript


def merge_speaker_segments(diarized_transcript: List[dict]) -> List[dict]:
    """
    Merges consecutive segments from the same speaker into a single segment.

    Args:
        diarized_transcript: A list of diarized ASR segments.

    Returns:
        A new list of merged segments.
    """
    if not diarized_transcript:
        return []

    merged_segments = []
    current_segment = diarized_transcript[0].copy() # Start with a copy of the first segment

    for i in range(1, len(diarized_transcript)):
        next_segment = diarized_transcript[i]

        if next_segment['speaker'] == current_segment['speaker']:
            # Merge if speakers are the same
            current_segment['end'] = next_segment['end']
            current_segment['text'] += " " + next_segment['text']
        else:
            # Speaker changed, save current_segment and start a new one
            merged_segments.append(current_segment)
            current_segment = next_segment.copy()
    
    # Add the last current_segment after the loop
    merged_segments.append(current_segment)

    return merged_segments


class StepProfiler:
    """Tracks execution time for numbered steps."""

    def __init__(self):
        self.records: List[dict] = []

    @contextmanager
    def track(self, name: str):
        start = time.perf_counter()
        record = {"name": name, "duration": 0.0, "status": "completed"}
        try:
            yield
        except Exception:
            record["status"] = "failed"
            raise
        finally:
            record["duration"] = time.perf_counter() - start
            self.records.append(record)

    def mark_skipped(self, name: str, reason: str):
        self.records.append({
            "name": name,
            "duration": 0.0,
            "status": f"skipped ({reason})",
        })


STEP_LABELS = {
    "frame_extraction": "Step 1: Frame Extraction",
    "ocr": "Step 2: OCR on frames",
    "smooth": "Step 3: Smoothing and Merging Timeline",
    "export_visual": "Step 4: Exporting Visual Timeline",
    "asr": "Step 5: Audio Transcription (ASR)",
    "match": "Step 6: Matching ASR segments to Speakers",
    "handle_unknown": "Step 7: Handling UNKNOWN speakers",
    "merge": "Step 8: Merging Consecutive Speaker Segments",
    "export_txt": "Step 9: Exporting to simple TXT format",
}


def format_duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    remaining = seconds - (minutes * 60)
    return f"{minutes}m {remaining:.1f}s"


def print_step_summary(profiler: StepProfiler, script_start_time: float):
    total_runtime = time.perf_counter() - script_start_time
    print("\n--- Execution Time Summary ---")
    print(f"Total runtime: {format_duration(total_runtime)}")
    if not profiler.records:
        print("No step timings recorded.")
        return
    for record in profiler.records:
        status = record["status"]
        if status.startswith("skipped"):
            print(f"{record['name']}: {status}")
            continue
        suffix = "" if status == "completed" else f" ({status})"
        print(f"{record['name']}: {format_duration(record['duration'])}{suffix}")


if __name__ == '__main__':
    # --- Argument Parser ---
    parser = argparse.ArgumentParser(description="Process a video file to create a diarized transcript.")
    parser.add_argument('--video_path', type=str, help='Absolute path to the video file to process.')
    parser.add_argument('--dev', action='store_true', help='Enable developer mode to keep temporary files after execution.')
    parser.add_argument(
        '--video_mode',
        choices=['no-video-no-sharing', 'cloud-recording'],
        default='no-video-no-sharing',
        help='Select video template: legacy no-video-no-sharing or cloud-recording.',
    )
    parser.add_argument('--start_time', type=float, default=None, help='Optional start time (in seconds) to limit processing.')
    parser.add_argument('--end_time', type=float, default=None, help='Optional end time (in seconds) to limit processing.')
    args = parser.parse_args()

    profiler = StepProfiler()
    script_start_time = time.perf_counter()

    # --- Configuration ---
    # All generated files will be stored in this temporary directory
    temp_dir = '.temp'
    os.makedirs(temp_dir, exist_ok=True)

    # Determine final video path
    video_path = args.video_path
    if not video_path:
        video_path = input("Please enter the absolute path to the video file: ").strip().strip('"')

    # Check if the video file exists
    while not os.path.exists(video_path):
        print(f"Error: Video file not found at '{video_path}'.")
        video_path = input("Please enter the correct absolute path to the video file: ").strip().strip('"')

    clip_start = args.start_time
    clip_end = args.end_time

    if clip_start is not None and clip_start < 0:
        parser.error('start_time must be greater than or equal to 0.')
    if clip_end is not None and clip_end <= 0:
        parser.error('end_time must be greater than 0.')
    if clip_start is not None and clip_end is not None and clip_end <= clip_start:
        parser.error('end_time must be greater than start_time.')

    clip_requested = clip_start is not None or clip_end is not None
    time_offset = clip_start if clip_start is not None else 0.0

    # Define output paths for temporary files
    frames_dir = os.path.join(temp_dir, 'frames')
    visual_timeline_json_path = os.path.join(temp_dir, 'visual_timeline.json')
    asr_timeline_json_path = os.path.join(temp_dir, 'asr_timeline.json')
    diarized_transcript_json_path = os.path.join(temp_dir, 'diarized_transcript.json')
    final_diarized_transcript_json_path = os.path.join(temp_dir, 'final_diarized_transcript.json')

    # Define output path for the final transcript next to the original video
    video_dir = os.path.dirname(video_path)
    video_filename_without_ext = os.path.splitext(os.path.basename(video_path))[0]
    simple_txt_output_path = os.path.join(video_dir, f"{video_filename_without_ext}_transcript.txt")

    # --- Script Parameters ---
    FPS = 2  # Frames per second, MUST MATCH the fps value in the ffmpeg command
    LEGACY_CROP_FILTER = "crop=w=in_w/3:h=in_h/11:x=in_w/3:y=in_h*5/11"
    ASR_ENGINE = "openai-whisper"  # "faster-whisper" or "openai-whisper"
    WHISPER_MODEL_SIZE = "turbo"  # "tiny", "base", "small", "medium", "large"
    ASR_DEVICE = "cuda"  # "cuda" or "cpu"
    CLOUD_TOLERANCE = 8
    CLOUD_MIN_AREA = 2000

    # --- Main Execution Logic ---
    try:
        speaker_timeline = None
        asr_timeline = None

        if clip_requested:
            print("\n--- Partial processing requested. Clearing existing intermediate files. ---")
            if os.path.isdir(frames_dir):
                shutil.rmtree(frames_dir)
            for stale_path in [
                visual_timeline_json_path,
                asr_timeline_json_path,
                diarized_transcript_json_path,
                final_diarized_transcript_json_path,
            ]:
                if os.path.exists(stale_path):
                    os.remove(stale_path)

        # --- Step 1: Frame Extraction ---
        crop_filter = LEGACY_CROP_FILTER if args.video_mode == 'no-video-no-sharing' else None
        if not os.path.exists(frames_dir) or not os.listdir(frames_dir):
            with profiler.track(STEP_LABELS["frame_extraction"]):
                extract_frames(
                    video_path,
                    frames_dir,
                    FPS,
                    crop_filter=crop_filter,
                    start_time=clip_start,
                    end_time=clip_end,
                )
        else:
            print(f"--- Found existing frames in '{frames_dir}'. Skipping Step 1. ---")
            profiler.mark_skipped(STEP_LABELS["frame_extraction"], "existing frames reused")

        # --- Steps 2-4: Visual Timeline Generation or Loading ---
        if os.path.exists(visual_timeline_json_path):
            print(f"--- Found '{visual_timeline_json_path}'. Loading it and skipping Steps 2-4. ---")
            with open(visual_timeline_json_path, 'r', encoding='utf-8') as f:
                speaker_timeline = json.load(f)
            print(f"Loaded {len(speaker_timeline)} speaker segments.")
            profiler.mark_skipped(STEP_LABELS["ocr"], "cached visual timeline reused")
            profiler.mark_skipped(STEP_LABELS["smooth"], "cached visual timeline reused")
            profiler.mark_skipped(STEP_LABELS["export_visual"], "cached visual timeline reused")
        else:
            print("\n--- Step 2: OCR on frames ---")
            with profiler.track(STEP_LABELS["ocr"]):
                if args.video_mode == 'cloud-recording':
                    visual_timeline = ocr_frames_cloud_recording(
                        frames_dir,
                        tolerance=CLOUD_TOLERANCE,
                        min_area=CLOUD_MIN_AREA,
                    )
                else:
                    visual_timeline = ocr_frames(frames_dir)
            print(f"\nProcessed {len(visual_timeline)} frames with recognized text.\n")

            if not visual_timeline:
                print("OCR timeline is empty, skipping subsequent visual processing steps.")
                profiler.mark_skipped(STEP_LABELS["smooth"], "no OCR timeline")
                profiler.mark_skipped(STEP_LABELS["export_visual"], "no OCR timeline")
            else:
                print("--- Step 3: Smoothing and Merging Timeline ---")
                with profiler.track(STEP_LABELS["smooth"]):
                    merged_timeline = smooth_and_merge_timeline(visual_timeline)

                    speaker_timeline = []
                    for start_frame, end_frame, speaker in merged_timeline:
                        speaker_timeline.append({
                            "start_time": round(time_offset + (start_frame / FPS), 2),
                            "end_time": round(time_offset + (end_frame / FPS), 2),
                            "speaker": speaker
                        })

                print("\n--- Step 4: Exporting Visual Timeline ---")
                with profiler.track(STEP_LABELS["export_visual"]):
                    export_timeline_to_json(speaker_timeline, visual_timeline_json_path)

        # --- Verification of Speaker Timeline ---
        if speaker_timeline:
            print("\n--- Speaker Timeline Ready ---")
            for segment in speaker_timeline:
                print(f"{segment['start_time']:.2f}s - {segment['end_time']:.2f}s: {segment['speaker']}")

        # --- Step 5: Audio Transcription (ASR) ---
        print("\n--- Step 5: Audio Transcription (ASR) ---")
        if os.path.exists(asr_timeline_json_path):
            print(f"--- Found '{asr_timeline_json_path}'. Loading it and skipping ASR. ---")
            with open(asr_timeline_json_path, 'r', encoding='utf-8') as f:
                asr_timeline = json.load(f)
            print(f"Loaded {len(asr_timeline)} ASR segments.")
            profiler.mark_skipped(STEP_LABELS["asr"], "cached ASR timeline reused")
        else:
            try:
                with profiler.track(STEP_LABELS["asr"]):
                    transcribe_audio(
                        video_path,
                        asr_timeline_json_path,
                        ASR_ENGINE,
                        WHISPER_MODEL_SIZE,
                        start_time=clip_start,
                        end_time=clip_end,
                        time_offset=time_offset,
                        temp_dir=temp_dir,
                        device_preference=ASR_DEVICE,
                    )
            except RuntimeError as exc:
                print(f"Error during audio transcription: {exc}")
                raise SystemExit(1)
            if os.path.exists(asr_timeline_json_path):
                with open(asr_timeline_json_path, 'r', encoding='utf-8') as f:
                    asr_timeline = json.load(f)

        # --- Step 6: Matching ASR segments with Speaker Timeline ---
        if speaker_timeline and asr_timeline:
            print("\n--- Step 6: Matching ASR segments to Speakers ---")
            with profiler.track(STEP_LABELS["match"]):
                diarized_transcript = match_asr_to_speakers(asr_timeline, speaker_timeline)
                with open(diarized_transcript_json_path, 'w', encoding='utf-8') as f:
                    json.dump(diarized_transcript, f, ensure_ascii=False, indent=4)
            print(f"Diarized transcript successfully exported to {diarized_transcript_json_path}")

            # --- Step 7: Handling UNKNOWN speakers ---
            print("\n--- Step 7: Handling UNKNOWN speakers ---")
            with profiler.track(STEP_LABELS["handle_unknown"]):
                diarized_transcript = handle_unknown_speakers(diarized_transcript)

            # --- Step 8: Merging consecutive speaker segments ---
            print("\n--- Step 8: Merging Consecutive Speaker Segments ---")
            with profiler.track(STEP_LABELS["merge"]):
                final_diarized_transcript = merge_speaker_segments(diarized_transcript)
                with open(final_diarized_transcript_json_path, 'w', encoding='utf-8') as f:
                    json.dump(final_diarized_transcript, f, ensure_ascii=False, indent=4)
            print(f"Final merged transcript successfully exported to {final_diarized_transcript_json_path}")

            # --- Step 9: Exporting to simple TXT format ---
            print("\n--- Step 9: Exporting to simple TXT format ---")
            with profiler.track(STEP_LABELS["export_txt"]):
                export_to_simple_txt(final_diarized_transcript, simple_txt_output_path)

            print("\n--- Final Merged Transcript Preview ---")
            for segment in final_diarized_transcript[:10]:
                print(f"[{segment['start']:.2f}s -> {segment['end']:.2f}s] {segment['speaker']}: {segment['text']}")
            if len(final_diarized_transcript) > 10:
                print("... (truncated for brevity)")
        else:
            print("\nSkipping further steps: Both speaker timeline and ASR timeline are required.")
            profiler.mark_skipped(STEP_LABELS["match"], "missing visual or ASR timeline")
            profiler.mark_skipped(STEP_LABELS["handle_unknown"], "missing visual or ASR timeline")
            profiler.mark_skipped(STEP_LABELS["merge"], "missing visual or ASR timeline")
            profiler.mark_skipped(STEP_LABELS["export_txt"], "missing visual or ASR timeline")

    finally:
        # --- Final Cleanup ---
        if not args.dev:
            if os.path.exists(temp_dir):
                print(f"\n--- Cleaning up temporary files in '{temp_dir}' ---")
                shutil.rmtree(temp_dir)
                print("Cleanup complete.")
        else:
            print(f"\n--- Developer mode enabled. Temporary files in '{temp_dir}' were not deleted. ---")

        print_step_summary(profiler, script_start_time)

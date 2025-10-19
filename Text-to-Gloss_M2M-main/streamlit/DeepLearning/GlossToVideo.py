import os
import shutil
import pandas as pd
import glob
import re
import subprocess
import json
import zipfile
import tarfile
import shutil



class VideoLookup:
    """
    Class to perform video lookup and concatenation for signs and fingerspelling.
    """

    # -------------------------- Config --------------------------
    current_dir = os.path.dirname(os.path.abspath(__file__))
    streamlit_dir = os.path.dirname(current_dir)

    # Known gloss-to-video lookup
    REQ_FILES_ZIP = os.path.join(streamlit_dir, "Data", "gloss2video_files.zip")
    REQ_FILES_DIR = os.path.join(streamlit_dir, "Data", "gloss2video_files")

    LOOKUP_DIR = os.path.join(current_dir, REQ_FILES_DIR, "gloss2pose-lookup", "lookup")
    VIDEO_METADATA_FILEPATH = os.path.join(current_dir, REQ_FILES_DIR, "video-metadata.csv")

    # Outputs
    OUTPUT_DIR = os.path.join(current_dir, "results")
    print(OUTPUT_DIR + " 000000000000000000000000000")

    # Fingerspelling dataset: one subfolder per letter (A/, B/, C/, ...)
    FINGERSPELL_DIR = os.path.join(current_dir, REQ_FILES_DIR, "letters_dataset_OpenPose", "video_data")

    # Per-letter clip settings
    FINGERSPELL_VIDEO_EXTS = ["mp4"]
    FINGERSPELL_DURATION_SEC = 1  # fixed duration per letter
    FINGERSPELL_FPS = 25

    # -----------------------------------------------------------

    def __init__(self):
        """
        Initializes the VideoLookup class, preparing all necessary files and models.
        This includes unpacking compressed datasets and loading metadata.
        """
        print("Initializing VideoLookup...")

        # # Unpack fingerspelling dataset if needed
        if not os.path.exists(self.REQ_FILES_DIR):
            print(f"Unpacking all reuired data from {self.REQ_FILES_ZIP}...")
            with zipfile.ZipFile(self.REQ_FILES_ZIP, 'r') as zip_ref:
                zip_ref.extractall(self.REQ_FILES_DIR)

        # Load video metadata
        self.metadata_df = self._load_metadata(self.VIDEO_METADATA_FILEPATH)

        print("Initialization complete.")

    def _check_ffmpeg_installation(self):
        """Check if ffmpeg and ffprobe are available in PATH"""
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            raise RuntimeError(
                "FFmpeg not found! Please install FFmpeg and add it to your system PATH.\n"
                "Download from: https://www.gyan.dev/ffmpeg/builds/\n"
                "Then add the bin folder to your system PATH environment variable."
            )

    def _load_metadata(self, metadata_csv):
        """
        Helper method to load and preprocess video metadata.
        """
        df = pd.read_csv(metadata_csv, encoding='utf-8')
        df["Gloss Variant"] = df["Gloss Variant"].str.rstrip("+")
        return df

    def _normalize_video(self, src_video: str, dst_video: str, duration_s: float = None, fps: int = 25):
        """
        Re-encodes a video to a standard format, optionally enforcing fixed duration and FPS.
        """
        # Check if FFmpeg is installed
        self._check_ffmpeg_installation()
        
        vf = f"fps={fps}"
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-y",
            "-i", src_video,
        ]

        if duration_s:
            cmd += ["-t", str(duration_s)]
            cmd += ["-vf", vf]
        else:
            cmd += ["-vf", vf]

        cmd += [
            "-an",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            dst_video,
        ]

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"[normalize_video] ffmpeg failed:\n{res.stderr.strip()}")

    def _find_fingerspelling_video(self, letter):
        """
        Finds a video for a given fingerspelled letter from the dataset.
        """
        if not letter.isalpha():
            return None

        allowed_exts = {ext.lower() for ext in self.FINGERSPELL_VIDEO_EXTS}

        for folder in (letter.upper(), letter.lower()):
            base = os.path.join(self.FINGERSPELL_DIR, folder)
            if not os.path.isdir(base):
                continue

            all_paths = glob.glob(os.path.join(base, "**", "*"), recursive=True)
            candidates = [
                p for p in all_paths
                if os.path.isfile(p) and os.path.splitext(p)[1][1:].lower() in allowed_exts
            ]

            if candidates:
                candidates.sort(key=lambda p: (os.path.getsize(p), p))
                return candidates[-1]

        return None

    def _fingerspell_word_to_clips(self, word, out_dir):
        """
        Converts a word into a list of normalized letter video clips.
        """
        clips = []
        safe_word = re.sub(r"[^A-Za-z0-9_.-]+", "_", word) or "UNKNOWN"
        letters = [ch for ch in word if ch.isalpha()]

        if not letters:
            print(f"[warn] '{word}': no alphabetic characters to fingerspell; skipping.")
            return []

        for i, ch in enumerate(letters):
            vid = self._find_fingerspelling_video(ch)
            if vid is None:
                print(f"[warn] '{word}': no video for letter '{ch}', skipping this letter.")
                continue

            clip_path = os.path.join(out_dir, f"fs_{safe_word}_{i:02d}_{ch.upper()}.mp4")
            self._normalize_video(
                src_video=vid,
                dst_video=clip_path,
                duration_s=self.FINGERSPELL_DURATION_SEC,
                fps=self.FINGERSPELL_FPS,
            )
            clips.append(clip_path)

        if not clips:
            print(f"[warn] '{word}': no letters could be rendered from fingerspelling dataset; skipping.")
        return clips

    def _ffprobe_size(self, path: str):
        """
        Gets video dimensions using ffprobe.
        """
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "json", path],
            capture_output=True, text=True
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr)
        j = json.loads(res.stdout)
        w = int(j["streams"][0]["width"])
        h = int(j["streams"][0]["height"])
        return w, h

    def _concat_videos_filter_normalize(self, video_paths, output_path, fps=25, crf=18, target_size=None,
                                        mov_slowdown=1.0):
        """
        Concatenates and normalizes multiple video clips into a single output file.
        """
        if not video_paths:
            raise ValueError("No videos to concatenate.")
        bad = [p for p in video_paths if (not os.path.isfile(p) or os.path.getsize(p) == 0)]
        if bad:
            raise FileNotFoundError(f"Missing/empty inputs: {bad}")

        if target_size is None:
            W, H = self._ffprobe_size(video_paths[0])
        else:
            W, H = target_size

        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        for p in video_paths:
            cmd += ["-i", p]

        n = len(video_paths)
        chains = []
        for i, p in enumerate(video_paths):
            is_mov = os.path.splitext(p)[1].lower() == ".mov"
            parts = [f"[{i}:v]"]
            if is_mov and mov_slowdown and mov_slowdown != 1.0:
                parts.append(f"setpts={mov_slowdown}*PTS,")
            parts.append(
                f"scale=w={W}:h={H}:force_original_aspect_ratio=decrease,"
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,"
                f"fps={fps}[v{i}]"
            )
            chains.append("".join(parts))

        chain = ";".join(chains)
        concat_inputs = "".join(f"[v{i}]" for i in range(n))
        filtergraph = f"{chain};{concat_inputs}concat=n={n}:v=1:a=0[v]"

        cmd += [
            "-filter_complex", filtergraph,
            "-map", "[v]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", str(crf), "-preset", "veryfast",
            "-movflags", "+faststart",
            output_path,
        ]

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"[concat_videos_filter_normalize] ffmpeg failed:\n{res.stderr.strip()}")

    def run_local_lookup(self, gloss_tokens):
        """
        Performs the main lookup logic, finding and concatenating videos for a list of glosses.
        """
        if os.path.isdir(self.OUTPUT_DIR):
            shutil.rmtree(self.OUTPUT_DIR)
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)

        if not os.path.isdir(self.FINGERSPELL_DIR):
            raise FileNotFoundError(f"Fingerspelling directory not found: {self.FINGERSPELL_DIR}")

        all_segments = []
        for term in gloss_tokens:
            ids = self.metadata_df.loc[self.metadata_df["Gloss Variant"] == term, "id"].tolist()
            print(f"-> '{term}' -> metadata IDs: {ids}")
            found = False

            for pid in ids:
                mov_pattern = os.path.join(self.LOOKUP_DIR, "**", f"*{pid}*.mov")
                candidates = glob.glob(mov_pattern, recursive=True)
                if not candidates:
                    mp4_pattern = os.path.join(self.LOOKUP_DIR, "**", f"*{pid}*.mp4")
                    candidates = glob.glob(mp4_pattern, recursive=True)

                if candidates:
                    src = candidates[0]
                    dst = os.path.join(self.OUTPUT_DIR, os.path.basename(src))
                    self._normalize_video(src, dst)  # normalize lookup videos too
                    all_segments.append(dst)
                    print(f" ~~~~~~~ copied for '{term}': {os.path.basename(src)}")
                    found = True
                    break

            if not found:
                print(f"no local clip found for '{term}', fingerspelling it")
                fs_clips = self._fingerspell_word_to_clips(term, self.OUTPUT_DIR)
                if fs_clips:
                    all_segments.extend(fs_clips)

        if not all_segments:
            print("No clips were found or created; exiting.")
            return

        combined = os.path.join(self.OUTPUT_DIR, "combined-pose.mp4")
        self._concat_videos_filter_normalize(all_segments, combined, fps=25, mov_slowdown=3.0)
        print(f"Combined video created at: {combined}")

        return combined

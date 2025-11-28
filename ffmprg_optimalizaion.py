import os
import argparse
import subprocess
import sys
import shutil


def check_ffmpeg():
    """Checks if FFmpeg is installed and accessible."""
    if shutil.which("ffmpeg") is None:
        print("Error: FFmpeg is not installed or not in the system PATH.")
        print("Please install FFmpeg:")
        print("  - Mac: brew install ffmpeg")
        print("  - Windows: choco install ffmpeg (or download from website)")
        print("  - Linux: sudo apt install ffmpeg")
        sys.exit(1)


def optimize_m4a_for_gemini(input_path, output_path, target_bitrate="32k"):
    """
    Optimizes an m4a file using FFmpeg directly.
    This bypasses the pydub/audioop Python 3.13 incompatibility.
    """

    # Ensure the output directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"--- Processing: {input_path} ---")

    # Construct FFmpeg command
    # -i: Input file
    # -ac 1: Set audio channels to 1 (Mono)
    # -ar 16000: Set audio sample rate to 16kHz
    # -c:a aac: Use AAC codec
    # -b:a: Set audio bitrate
    # -y: Overwrite output file without asking
    # -vn: Disable video stream if present

    cmd = [
        "ffmpeg",
        "-y",  # Overwrite output
        "-i",
        input_path,
        "-vn",  # Strip any video/cover art
        "-ac",
        "1",  # Mix to Mono
        "-ar",
        "16000",  # Resample to 16kHz
        "-c:a",
        "aac",  # AAC Codec
        "-b:a",
        target_bitrate,
        output_path,
    ]

    try:
        # Run FFmpeg
        # We capture stdout/stderr to keep the console clean,
        # but print them if there's an error.
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            print(f"Error converting {input_path}:")
            print(result.stderr)
            return

        # Calculate stats
        if os.path.exists(output_path):
            original_file_size = os.path.getsize(input_path)
            new_file_size = os.path.getsize(output_path)
            reduction = 0
            if original_file_size > 0:
                reduction = (
                    (original_file_size - new_file_size) / original_file_size
                ) * 100

            print(f"Success! Saved to: {output_path}")
            print(
                f"Original: {original_file_size / 1024 / 1024:.2f} MB -> Optimized: {new_file_size / 1024 / 1024:.2f} MB"
            )
            print(f"Reduction: {reduction:.2f}%")
        else:
            print("Error: Output file was not created.")

    except Exception as e:
        print(f"An unexpected error occurred: {e}")


def process_batch(input_folder, output_folder, bitrate):
    """
    Process all m4a files in a directory.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output directory: {output_folder}")

    # List all m4a files
    files = [f for f in os.listdir(input_folder) if f.lower().endswith(".m4a")]

    if not files:
        print(f"No .m4a files found in {input_folder}")
        return

    print(f"Found {len(files)} files to process in batch...")

    for i, filename in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] Processing {filename}...")
        in_path = os.path.join(input_folder, filename)
        out_path = os.path.join(output_folder, filename)
        optimize_m4a_for_gemini(in_path, out_path, bitrate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optimize M4A for Gemini (FFmpeg Direct)"
    )
    parser.add_argument(
        "input", help="Path to input m4a file OR folder containing m4a files"
    )
    parser.add_argument("output", help="Path to save output file OR folder")
    parser.add_argument(
        "--bitrate", default="32k", help="Target bitrate (default: 32k)"
    )

    args = parser.parse_args()

    # Verify FFmpeg is installed before starting
    check_ffmpeg()

    if os.path.isdir(args.input):
        # Batch mode
        print(f"Batch processing folder: {args.input}")
        process_batch(args.input, args.output, args.bitrate)
    else:
        # Single file mode
        optimize_m4a_for_gemini(args.input, args.output, args.bitrate)

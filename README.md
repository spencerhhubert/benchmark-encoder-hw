# benchmark-encoder-hw

A small benchmark for the Sorter camera pipeline. It proves the camera→encode
flow works top-to-bottom and answers one question:

> **Can a Python stack (PyAV) reach a *hardware* video encoder on this machine,
> and how much cheaper is it than the software VP8 the dashboard uses today?**

## Why

The Sorter dashboard streams 3 camera feeds over WebRTC (`aiortc`), which encodes
**VP8 in software**. Measured on the Orange Pi 5: ~335% CPU, 85–88 °C, with the
backend otherwise idle. VP8 has **no hardware encoder** on either platform we run
on. H.264 does — macOS **VideoToolbox** and the RK3588 **VPU**. Before migrating
the real pipeline to H.264 we need hard numbers, on both machines:

- Is the hardware encoder actually reachable from PyAV (the backend's media lib)?
- How much CPU does it save vs software VP8?
- Does it hold up running 3 streams at once (the real dashboard load)?

## Run

Needs [uv](https://docs.astral.sh/uv/). uv creates the venv and installs deps on
first run.

```sh
uv run python encoder_benchmark.py                      # auto: Mac FaceTime cam / Pi cameras
uv run python encoder_benchmark.py --cameras 0 2 4      # explicit camera indices
uv run python encoder_benchmark.py --resolution 2560x1440
uv run python encoder_benchmark.py --no-camera          # synthetic frames, no camera needed
uv run python encoder_benchmark.py --verify             # also write sample clips to ./encoder_benchmark_out/
```

On macOS the first run triggers a camera-permission prompt for the terminal. If
denied, the tool falls back to synthetic frames (the encoder numbers are still
valid — the camera is only the frame source).

## What it does

1. Probes the system `ffmpeg` and PyAV for candidate encoders.
2. Single-stream benchmark per encoder — fps, CPU cores used, ms/frame, bitrate.
3. Parallel benchmark — N encoders at once (default 3), aggregate fps + total CPU.
4. `--verify` writes a short clip per encoder so the output can be eyeballed.

Encoders tested: `libvpx` (VP8 software, the baseline), `libx264` (H.264
software), and per platform `h264_videotoolbox`/`hevc_videotoolbox` (Mac) or
`h264_rkmpp`/`hevc_rkmpp`/`h264_v4l2m2m` (Linux/RK3588).

CPU is measured with `getrusage` (process user+sys time ÷ wall time = cores
used). A hardware encoder offloads to the VPU/VideoToolbox ASIC, so it shows
**cpu-cores well below 1** while sustaining high fps; software encoders show
~1 core or more per stream.

## Reading the result

The final line says whether a hardware encoder was reachable from PyAV and the
CPU speedup vs software VP8. If none is reachable, PyAV's bundled ffmpeg lacks
it — on the Pi that means `h264_rkmpp` needs the `ffmpeg-rockchip` fork, or the
media path moves to GStreamer `webrtcbin`.

"""
Encoder benchmark / hardware-accelerator probe.

Proves the camera->encode pipeline works top-to-bottom and answers one question:
can a Python stack (PyAV) actually reach a HARDWARE video encoder on this
machine, and how much cheaper is it than the software VP8 that aiortc uses?

Run with uv (works on both the Mac and the Orange Pi):

    uv run python encoder_benchmark.py
    uv run python encoder_benchmark.py --cameras 0 2 4
    uv run python encoder_benchmark.py --resolution 2560x1440
    uv run python encoder_benchmark.py --no-camera          # synthetic frames
    uv run python encoder_benchmark.py --verify             # also write sample clips

Background: the Sorter dashboard streams 3 camera feeds via aiortc, which encodes
VP8 in software (~335% CPU, 85-88C on the Pi). VP8 has no hardware encoder on
either the RK3588 or a Mac; H.264 does (RK3588 VPU / macOS VideoToolbox). This
measures the real win and confirms whether the accelerator is reachable.
"""
from __future__ import annotations

import argparse
import io
import os
import platform
import resource
import subprocess
import sys
import threading
import time
from fractions import Fraction

import cv2
import numpy as np

SOFTWARE_ENCODERS = [
    ("libvpx", "VP8 software (libvpx) -- what aiortc streams today"),
    ("libx264", "H.264 software (libx264)"),
]
SOFTWARE_ENCODER_NAMES = {name for name, _ in SOFTWARE_ENCODERS}
MAC_HW_ENCODERS = [
    ("h264_videotoolbox", "H.264 hardware (macOS VideoToolbox)"),
    ("hevc_videotoolbox", "H.265 hardware (macOS VideoToolbox)"),
]
LINUX_HW_ENCODERS = [
    ("h264_rkmpp", "H.264 hardware (Rockchip MPP / RK3588 VPU)"),
    ("hevc_rkmpp", "H.265 hardware (Rockchip MPP / RK3588 VPU)"),
    ("h264_v4l2m2m", "H.264 hardware (generic V4L2 M2M kernel encoder)"),
]

ENCODER_OPTIONS = {
    "libvpx": {"deadline": "realtime", "cpu-used": "6"},
    "libx264": {"preset": "veryfast", "tune": "zerolatency"},
    "h264_videotoolbox": {"realtime": "true"},
    "hevc_videotoolbox": {"realtime": "true"},
    "h264_rkmpp": {},
    "hevc_rkmpp": {},
    "h264_v4l2m2m": {},
}


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Video encoder benchmark / accelerator probe")
    parser.add_argument("--cameras", nargs="+", type=int, default=None,
                        help="Camera indices to capture from. Default: [0] on Mac, auto-scan on Linux.")
    parser.add_argument("--resolution", default="1280x720", help="WxH to encode at (default 1280x720).")
    parser.add_argument("--fps", type=int, default=30, help="Frame rate to declare to the encoder.")
    parser.add_argument("--frames", type=int, default=300, help="Frames to encode per timed run.")
    parser.add_argument("--streams", type=int, default=3, help="Parallel streams for the multi-stream test.")
    parser.add_argument("--no-camera", action="store_true", help="Skip the camera, use synthetic frames.")
    parser.add_argument("--verify", action="store_true", help="Also write a short sample clip per encoder.")
    return parser.parse_args()


def _toFrame(arr: np.ndarray, pix_fmt: str, fps: int, idx: int):
    import av

    vf = av.VideoFrame.from_ndarray(arr, format="bgr24")
    vf = vf.reformat(format=pix_fmt)
    vf.pts = idx
    vf.time_base = Fraction(1, fps)
    return vf


def _containerFormat(encoder_name: str) -> str:
    if encoder_name.startswith("libvpx"):
        return "webm"
    return "mp4"


def encodeFrames(
    encoder_name: str,
    pool: list[np.ndarray],
    n: int,
    fps: int,
    bitrate: int,
    warmup: int,
    sink: io.IOBase | None = None,
) -> dict:
    """Encode warmup+n frames. Returns timing only (no CPU -- caller measures that)."""
    import av

    width = pool[0].shape[1]
    height = pool[0].shape[0]
    result: dict = {"ok": False, "error": None, "pix_fmt": None,
                    "wall": 0.0, "frames": 0, "bytes": 0}

    for pix_fmt in ("yuv420p", "nv12"):
        buf = sink if sink is not None else io.BytesIO()
        container = None
        try:
            container = av.open(buf, mode="w", format=_containerFormat(encoder_name))
            stream = container.add_stream(encoder_name, rate=fps)
            stream.width = width
            stream.height = height
            stream.pix_fmt = pix_fmt
            stream.bit_rate = bitrate
            opts = ENCODER_OPTIONS.get(encoder_name)
            if opts:
                stream.codec_context.options = dict(opts)
            # Cap software codecs to 1 thread so "cpu-cores" reads as cost-per-stream.
            # Hardware encoders ignore this -- they offload to the ASIC.
            if encoder_name in SOFTWARE_ENCODER_NAMES:
                stream.codec_context.thread_count = 1

            total_bytes = 0
            for i in range(warmup):
                for pkt in stream.encode(_toFrame(pool[i % len(pool)], pix_fmt, fps, i)):
                    total_bytes += pkt.size
                    container.mux(pkt)

            t0 = time.monotonic()
            for i in range(warmup, warmup + n):
                for pkt in stream.encode(_toFrame(pool[i % len(pool)], pix_fmt, fps, i)):
                    total_bytes += pkt.size
                    container.mux(pkt)
            for pkt in stream.encode():
                total_bytes += pkt.size
                container.mux(pkt)
            wall = time.monotonic() - t0
            container.close()

            result.update(ok=True, pix_fmt=pix_fmt, wall=wall, frames=n, bytes=total_bytes)
            return result
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass
            continue

    return result


def benchmarkEncoder(encoder_name: str, pool: list[np.ndarray], n: int, fps: int,
                     bitrate: int, warmup: int) -> dict:
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    timing = encodeFrames(encoder_name, pool, n, fps, bitrate, warmup)
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)

    out = {"encoder": encoder_name, **timing, "cpu_cores": 0.0,
           "fps": 0.0, "ms_per_frame": 0.0, "kb_per_frame": 0.0}
    if timing["ok"] and timing["wall"] > 0:
        out["fps"] = timing["frames"] / timing["wall"]
        out["cpu_cores"] = cpu / timing["wall"]
        out["ms_per_frame"] = timing["wall"] / timing["frames"] * 1000.0
        out["kb_per_frame"] = timing["bytes"] / timing["frames"] / 1024.0
    return out


def runParallel(encoder_name: str, pool: list[np.ndarray], n: int, fps: int,
                bitrate: int, warmup: int, streams: int) -> dict:
    per_stream: list[dict] = [None] * streams  # type: ignore

    def worker(idx: int) -> None:
        per_stream[idx] = encodeFrames(encoder_name, pool, n, fps, bitrate, warmup)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(streams)]
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)

    ok = all(s and s["ok"] for s in per_stream)
    total_frames = sum(s["frames"] for s in per_stream if s)
    return {
        "encoder": encoder_name,
        "ok": ok,
        "streams": streams,
        "wall": wall,
        "cpu_cores": cpu / wall if wall > 0 else 0.0,
        "aggregate_fps": total_frames / wall if wall > 0 else 0.0,
        "error": next((s["error"] for s in per_stream if s and s["error"]), None),
    }


def probeSystemFfmpeg() -> str:
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception as e:
        return f"  (system ffmpeg not found: {e})"
    wanted = ("videotoolbox", "rkmpp", "v4l2m2m", "libx264", "libvpx")
    hits = [ln.strip() for ln in out.splitlines()
            if any(w in ln for w in wanted) and ln.startswith(" ")]
    return "\n".join("  " + h for h in hits) if hits else "  (none of the candidate encoders found)"


def captureFrames(index: int, count: int, width: int, height: int) -> list[np.ndarray] | None:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    frames: list[np.ndarray] = []
    for _ in range(count + 5):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frames.append(cv2.resize(frame, (width, height)))
        if len(frames) >= count:
            break
    cap.release()
    return frames if len(frames) >= count else None


def makeSyntheticFrames(count: int, width: int, height: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    rng = np.random.default_rng(42)
    for i in range(count):
        img = rng.integers(0, 48, (height, width, 3), dtype=np.uint8)
        x = int((i / max(1, count)) * (width - 160))
        cv2.rectangle(img, (x, height // 2 - 80), (x + 160, height // 2 + 80), (0, 165, 255), -1)
        cv2.putText(img, f"frame {i}", (24, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        frames.append(img)
    return frames


def candidateEncoders() -> list[tuple[str, str]]:
    encoders = list(SOFTWARE_ENCODERS)
    if platform.system() == "Darwin":
        encoders += MAC_HW_ENCODERS
    else:
        encoders += LINUX_HW_ENCODERS
    return encoders


def main() -> int:
    args = parseArgs()
    try:
        width, height = (int(v) for v in args.resolution.lower().split("x"))
    except ValueError:
        print(f"bad --resolution {args.resolution!r}, expected WxH e.g. 1280x720")
        return 2

    try:
        import av
    except Exception as e:
        print(f"PyAV not importable: {e}\nRun under uv: uv run python encoder_benchmark.py")
        return 1
    av_version = getattr(av, "__version__", "?")
    ffmpeg_ver = str(getattr(av, "ffmpeg_version_info", "?"))

    bitrate = int(0.08 * width * height * args.fps)

    print("=" * 78)
    print("ENCODER BENCHMARK / ACCELERATOR PROBE")
    print("=" * 78)
    print(f"platform   : {platform.system()} {platform.machine()}  ({os.cpu_count()} CPUs)")
    print(f"PyAV       : av {av_version}  (bundled ffmpeg {ffmpeg_ver})")
    print(f"resolution : {width}x{height} @ {args.fps}fps   target bitrate ~{bitrate // 1000} kbps")
    print(f"workload   : {args.frames} frames/run, {args.streams} parallel streams")
    print("note       : software encoders capped at 1 thread -> cpu-cores = cost per stream;")
    print("             hardware encoders offload to the ASIC (cpu-cores well below 1).")
    print()
    print("system ffmpeg candidate encoders:")
    print(probeSystemFfmpeg())
    print()

    pool: list[np.ndarray] = []
    source = "synthetic"
    if not args.no_camera:
        indices = args.cameras
        if indices is None:
            indices = [0] if platform.system() == "Darwin" else [0, 2, 4]
        for idx in indices:
            grabbed = captureFrames(idx, 30, width, height)
            if grabbed:
                pool = grabbed
                source = f"camera index {idx}"
                break
            print(f"  camera index {idx}: could not capture (permission denied / no device?)")
    if not pool:
        pool = makeSyntheticFrames(30, width, height)
        if not args.no_camera:
            print("  -> falling back to synthetic frames")
    print(f"frame source: {source}  ({len(pool)} frames in pool)")
    print()

    print("-" * 78)
    print("SINGLE-STREAM BENCHMARK")
    print("-" * 78)
    print(f"{'encoder':<22}{'avail':<7}{'pixfmt':<9}{'fps':>8}{'cpu-cores':>11}{'ms/frame':>10}{'KB/frame':>10}")
    single: dict[str, dict] = {}
    for name, desc in candidateEncoders():
        res = benchmarkEncoder(name, pool, args.frames, args.fps, bitrate, warmup=8)
        single[name] = res
        if res["ok"]:
            print(f"{name:<22}{'yes':<7}{res['pix_fmt']:<9}{res['fps']:>8.1f}"
                  f"{res['cpu_cores']:>11.2f}{res['ms_per_frame']:>10.2f}{res['kb_per_frame']:>10.1f}")
        else:
            print(f"{name:<22}{'NO':<7}{'-':<9}{'-':>8}{'-':>11}{'-':>10}{'-':>10}")
        print(f"  {desc}")
        if not res["ok"]:
            print(f"  reason: {res['error']}")
    print()

    print("-" * 78)
    print(f"PARALLEL BENCHMARK ({args.streams} simultaneous streams -- the real dashboard load)")
    print("-" * 78)
    print(f"{'encoder':<22}{'ok':<6}{'aggregate-fps':>16}{'cpu-cores':>12}")
    for name, _ in candidateEncoders():
        if not single.get(name, {}).get("ok"):
            continue
        par = runParallel(name, pool, args.frames, args.fps, bitrate, warmup=8, streams=args.streams)
        status = "yes" if par["ok"] else "FAIL"
        print(f"{name:<22}{status:<6}{par['aggregate_fps']:>16.1f}{par['cpu_cores']:>12.2f}")
        if not par["ok"]:
            print(f"  reason: {par['error']}")
    print()

    if args.verify:
        out_dir = os.path.join(os.getcwd(), "encoder_benchmark_out")
        os.makedirs(out_dir, exist_ok=True)
        print("-" * 78)
        print(f"VERIFY -- writing sample clips to {out_dir}")
        print("-" * 78)
        for name, _ in candidateEncoders():
            if not single.get(name, {}).get("ok"):
                continue
            ext = "webm" if name.startswith("libvpx") else "mp4"
            path = os.path.join(out_dir, f"{name}.{ext}")
            with open(path, "wb") as fh:
                r = encodeFrames(name, pool, 60, args.fps, bitrate, warmup=4, sink=fh)
            size = os.path.getsize(path) if r["ok"] else 0
            print(f"  {name:<22} {'OK' if r['ok'] else 'FAIL':<5} {path}  ({size // 1024} KB)")
        print()

    print("=" * 78)
    base = single.get("libvpx")
    if base and base["ok"]:
        hw = [n for n, _ in (MAC_HW_ENCODERS if platform.system() == "Darwin" else LINUX_HW_ENCODERS)
              if single.get(n, {}).get("ok")]
        if hw:
            best = min(hw, key=lambda n: single[n]["cpu_cores"])
            b = single[best]
            speedup = base["cpu_cores"] / b["cpu_cores"] if b["cpu_cores"] > 0 else float("inf")
            print(f"HARDWARE ENCODER REACHABLE: {best}")
            print(f"  vs software VP8: {speedup:.1f}x less CPU per stream "
                  f"({base['cpu_cores']:.2f} -> {b['cpu_cores']:.2f} cores)")
        else:
            print("NO hardware encoder reachable from PyAV on this machine.")
            print("  PyAV's bundled ffmpeg likely lacks it -- see README for the integration path.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())

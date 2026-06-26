#!/usr/bin/env python3
"""
m4b_cleaner — Strip a repeating spoken author's note from every chapter
of an M4B audiobook using normalized cross-correlation fingerprinting.

Works in two modes:
  • Chapter mode  (default): scans the tail of each embedded chapter marker.
  • Full-scan mode (auto or --scan-full): slides the reference across the
    entire file in chunks — used when the M4B has no chapter markers.

Usage:
    python src/m4b_cleaner.py audiobook.m4b
    python src/m4b_cleaner.py audiobook.m4b --sample author_note.wav --dry-run
    python src/m4b_cleaner.py audiobook.m4b --sample author_note.wav --preview
    python src/m4b_cleaner.py audiobook.m4b --sample author_note.wav --format mp3
    python src/m4b_cleaner.py audiobook.m4b --sample author_note.wav --scan-full
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy.signal
import soundfile as sf


# ── constants ─────────────────────────────────────────────────────────────────

SR_MATCH = 8_000           # downsample rate for cross-correlation (Hz)
CANDIDATE_DURATION = 55.0  # seconds to pull from end of ch1 as candidate
DEFAULT_SEARCH_WINDOW = 90.0
DEFAULT_THRESHOLD = 0.55   # normalized correlation threshold (0–1)
DEFAULT_CHUNK_MINUTES = 8.0
# Auto-switch to full-scan when file has ≤1 chapter and is longer than this:
FULL_SCAN_AUTO_THRESHOLD_MIN = 30.0


# ── data types ────────────────────────────────────────────────────────────────

class Chapter(NamedTuple):
    idx: int
    title: str
    start: float   # absolute seconds
    end: float     # absolute seconds


class AudioInfo(NamedTuple):
    sample_rate: int
    channels: int
    bit_rate: int   # bits per second


# ── ffprobe / ffmpeg wrappers ─────────────────────────────────────────────────

def ffprobe_json(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_chapters", "-show_streams",
        str(path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def parse_chapters(probe: dict) -> list[Chapter]:
    return [
        Chapter(
            idx=int(ch.get("id", i)),
            title=ch.get("tags", {}).get("title", f"Chapter {i + 1}"),
            start=float(ch["start_time"]),
            end=float(ch["end_time"]),
        )
        for i, ch in enumerate(probe.get("chapters", []))
    ]


def parse_audio_info(probe: dict) -> AudioInfo:
    stream = next(
        (s for s in probe.get("streams", []) if s.get("codec_type") == "audio"),
        {},
    )
    bit_rate = stream.get("bit_rate") or probe.get("format", {}).get("bit_rate", "128000")
    return AudioInfo(
        sample_rate=int(stream.get("sample_rate", 44100)),
        channels=int(stream.get("channels", 2)),
        bit_rate=max(32_000, int(bit_rate)),
    )


def extract_wav(
    src: Path,
    out: Path,
    *,
    start: float = 0.0,
    end: float | None = None,
    ar: int | None = None,
    ac: int | None = None,
) -> None:
    """Extract a segment from src as WAV, optionally resampled/mixed to mono."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)]
    if start:
        cmd += ["-ss", f"{start:.6f}"]
    if end is not None:
        cmd += ["-to", f"{end:.6f}"]
    if ac is not None:
        cmd += ["-ac", str(ac)]
    if ar is not None:
        cmd += ["-ar", str(ar)]
    cmd.append(str(out))
    subprocess.run(cmd, check=True)


def load_wav_mono(path: Path) -> np.ndarray:
    data, _ = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data


# ── normalized cross-correlation ──────────────────────────────────────────────

def normalized_xcorr(reference: np.ndarray, audio: np.ndarray) -> np.ndarray:
    """
    Zero-mean normalized cross-correlation (NCC). Returns array of length
    len(audio)-len(ref)+1 with values in [-1, 1]; peaks near +1 = match.
    """
    n = len(reference)
    m = len(audio)
    if m < n:
        return np.zeros(1, dtype=np.float32)

    num_windows = m - n + 1

    ref = reference.astype(np.float64) - reference.mean()
    ref_ss = float(np.dot(ref, ref))
    if ref_ss < 1e-12:
        raise ValueError("Reference audio is effectively silent — cannot use as template.")

    aud = audio.astype(np.float64)

    cs = np.empty(m + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(aud, out=cs[1:])
    win_means = (cs[n:] - cs[:num_windows]) / n

    raw = scipy.signal.correlate(aud, ref, mode="valid")

    cs2 = np.empty(m + 1, dtype=np.float64)
    cs2[0] = 0.0
    np.cumsum(aud ** 2, out=cs2[1:])
    win_sq = cs2[n:] - cs2[:num_windows]
    win_ss = win_sq - n * win_means ** 2

    denom = np.sqrt(ref_ss * np.maximum(win_ss, 0.0))
    denom[denom < 1e-10] = 1.0
    return (raw / denom).astype(np.float32)


def best_match(reference: np.ndarray, audio: np.ndarray) -> tuple[float, float]:
    """Return (offset_seconds, peak_ncc_score) of the best match in audio."""
    xcorr = normalized_xcorr(reference, audio)
    idx = int(np.argmax(xcorr))
    return idx / SR_MATCH, float(xcorr[idx])


# ── chapter-based detection ───────────────────────────────────────────────────

def detect_cuts(
    src: Path,
    chapters: list[Chapter],
    reference: np.ndarray,
    search_window: float,
    threshold: float,
    tmp_dir: Path,
) -> dict[int, float]:
    """
    Scan the tail of each chapter for the author note.
    Returns {list_index: note_start_absolute_seconds}.
    """
    cuts: dict[int, float] = {}

    for i, ch in enumerate(chapters):
        ch_dur = ch.end - ch.start
        window = min(search_window, ch_dur)
        win_start = ch.end - window

        seg_wav = tmp_dir / f"search_{i:04d}.wav"
        extract_wav(src, seg_wav, start=win_start, end=ch.end, ar=SR_MATCH, ac=1)
        audio = load_wav_mono(seg_wav)
        seg_wav.unlink(missing_ok=True)

        offset, score = best_match(reference, audio)
        note_start = win_start + offset

        matched = score >= threshold
        mark = "✓" if matched else "✗"
        tail = f"  → cut @ {_ts(note_start)}" if matched else ""
        print(f"  [{mark}] ch {i+1:>3}  {ch.title[:38]:38s}  score={score:.3f}{tail}")
        if matched:
            cuts[i] = note_start

    return cuts


# ── full-file scan (for files without chapter markers) ────────────────────────

def scan_full_file(
    src: Path,
    reference: np.ndarray,
    threshold: float,
    total_dur: float,
    tmp_dir: Path,
    chunk_minutes: float = DEFAULT_CHUNK_MINUTES,
) -> list[float]:
    """
    Slide the reference across the entire file in overlapping chunks.
    Returns a sorted list of match start times (seconds).
    """
    ref_len = len(reference)
    ref_dur = ref_len / SR_MATCH
    chunk_secs = chunk_minutes * 60.0
    min_gap = ref_dur * 0.5  # deduplicate peaks within half a ref length

    matches: list[float] = []
    pos = 0.0
    chunk_idx = 0

    while pos < total_dur:
        # Extend each chunk by ref_dur so notes at the chunk boundary aren't missed
        chunk_end = min(total_dur, pos + chunk_secs + ref_dur)
        pct = pos / total_dur * 100
        print(f"\r  {_ts(pos)} / {_ts(total_dur)}  ({pct:.0f}%)…", end="", flush=True)

        seg_wav = tmp_dir / f"chunk_{chunk_idx:04d}.wav"
        extract_wav(src, seg_wav, start=pos, end=chunk_end, ar=SR_MATCH, ac=1)
        audio = load_wav_mono(seg_wav)
        seg_wav.unlink(missing_ok=True)

        if len(audio) >= ref_len:
            xcorr = normalized_xcorr(reference, audio)
            min_dist = max(1, int(min_gap * SR_MATCH))
            peaks, _ = scipy.signal.find_peaks(
                xcorr, height=threshold, distance=min_dist
            )
            for peak_idx in peaks:
                abs_t = pos + peak_idx / SR_MATCH
                # Deduplicate across chunk boundaries
                if not matches or (abs_t - matches[-1]) >= min_gap:
                    matches.append(abs_t)

        pos += chunk_secs
        chunk_idx += 1

    print(f"\r  {_ts(total_dur)} / {_ts(total_dur)}  (100%)          ")
    return sorted(matches)


# ── segment assembly ──────────────────────────────────────────────────────────

def keep_segments(
    chapters: list[Chapter], cuts: dict[int, float]
) -> list[tuple[float, float]]:
    """Chapter-mode: keep everything except note tails."""
    segs: list[tuple[float, float]] = []
    for i, ch in enumerate(chapters):
        if i in cuts:
            note_start = cuts[i]
            if note_start > ch.start + 0.5:
                segs.append((ch.start, note_start))
        else:
            segs.append((ch.start, ch.end))
    return segs


def keep_segments_from_matches(
    matches: list[float],
    note_dur: float,
    total_dur: float,
) -> list[tuple[float, float]]:
    """Full-scan mode: excise [match, match+note_dur] from the timeline."""
    segs: list[tuple[float, float]] = []
    cursor = 0.0
    for t in matches:
        cut_end = min(total_dur, t + note_dur)
        if t > cursor + 0.1:
            segs.append((cursor, t))
        cursor = cut_end
    if cursor < total_dur - 0.1:
        segs.append((cursor, total_dur))
    return segs


def retime_chapters(
    chapters: list[Chapter],
    cuts: dict[int, float],
    segments: list[tuple[float, float]],
) -> list[tuple[str, float, float]]:
    """Return [(title, new_start, new_end)] with adjusted timestamps."""
    total_dur = sum(e - s for s, e in segments)
    removed = 0.0
    result: list[tuple[str, float, float]] = []
    for i, ch in enumerate(chapters):
        new_start = ch.start - removed
        if i in cuts:
            new_end = cuts[i] - removed
            removed += ch.end - cuts[i]
        else:
            new_end = ch.end - removed
        result.append((ch.title, new_start, new_end))
    if result:
        title, start, _ = result[-1]
        result[-1] = (title, start, total_dur)
    return result


# ── ffmetadata ────────────────────────────────────────────────────────────────

def _escape_meta(s: str) -> str:
    s = s.replace("\\", "\\\\")
    s = s.replace("=", "\\=")
    s = s.replace(";", "\\;")
    s = s.replace("#", "\\#")
    s = s.replace("\n", "\\\n")
    return s


def write_ffmetadata(
    probe: dict,
    chapter_times: list[tuple[str, float, float]],
    out: Path,
) -> None:
    tags = probe.get("format", {}).get("tags", {})
    lines = [";FFMETADATA1\n"]
    for k, v in tags.items():
        if k.lower() not in {"encoder"}:
            lines.append(f"{_escape_meta(k)}={_escape_meta(str(v))}\n")
    lines.append("\n")
    for title, start, end in chapter_times:
        lines += [
            "[CHAPTER]\n",
            "TIMEBASE=1/1000\n",
            f"START={int(start * 1000)}\n",
            f"END={int(end * 1000)}\n",
            f"title={_escape_meta(title)}\n",
            "\n",
        ]
    out.write_text("".join(lines), encoding="utf-8")


# ── ffmpeg output ─────────────────────────────────────────────────────────────

def build_output(
    src: Path,
    segments: list[tuple[float, float]],
    chapter_times: list[tuple[str, float, float]],
    probe: dict,
    audio_info: AudioInfo,
    out_path: Path,
    fmt: str,
    tmp_dir: Path,
) -> None:
    """Assemble keep segments via ffmpeg concat demuxer and re-encode."""
    concat_list = tmp_dir / "concat.txt"
    src_posix = src.resolve().as_posix()
    lines = []
    for start, end in segments:
        lines.append(f"file '{src_posix}'")
        lines.append(f"inpoint {start:.6f}")
        lines.append(f"outpoint {end:.6f}")
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    meta = tmp_dir / "meta.txt"
    write_ffmetadata(probe, chapter_times, meta)

    if fmt == "mp3":
        codec_args = ["-c:a", "libmp3lame", "-q:a", "2"]
    else:
        codec_args = [
            "-c:a", "aac",
            "-b:a", str(audio_info.bit_rate),
            "-f", "mp4",
        ]

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-i", str(meta),
        "-map", "0:a",
        "-map_metadata", "1",
        *codec_args,
        str(out_path),
    ]
    print("\nEncoding output…")
    subprocess.run(cmd, check=True)


# ── preview export ────────────────────────────────────────────────────────────

def export_previews(
    src: Path,
    chapters: list[Chapter],
    cuts: dict[int, float],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, note_start in sorted(cuts.items()):
        ch = chapters[i]
        p_start = max(ch.start, note_start - 5.0)
        p_end = min(ch.end, note_start + 80.0)
        out = out_dir / f"ch{i+1:03d}_match.wav"
        extract_wav(src, out, start=p_start, end=p_end)
        print(f"  {out.name}  ({_ts(p_start)} → {_ts(p_end)})")


def export_previews_from_matches(
    src: Path,
    matches: list[float],
    note_dur: float,
    total_dur: float,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, t in enumerate(matches):
        p_start = max(0.0, t - 5.0)
        p_end = min(total_dur, t + note_dur + 5.0)
        out = out_dir / f"match_{i+1:03d}.wav"
        extract_wav(src, out, start=p_start, end=p_end)
        print(f"  {out.name}  ({_ts(p_start)} → {_ts(p_end)})")


# ── candidate extraction ──────────────────────────────────────────────────────

def extract_candidate(src: Path, chapters: list[Chapter], out: Path) -> float:
    ch = chapters[0]
    start = max(ch.start, ch.end - CANDIDATE_DURATION)
    extract_wav(src, out, start=start, end=ch.end)
    return start


# ── helpers ───────────────────────────────────────────────────────────────────

def _ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def _check_tools() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if not shutil.which(t)]
    if missing:
        sys.exit(
            f"Error: {', '.join(missing)} not found in PATH.\n"
            "Install ffmpeg: https://ffmpeg.org/download.html"
        )


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="m4b-cleaner",
        description="Remove a repeating spoken author's note from every chapter of an M4B audiobook.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  # Auto-extract candidate from chapter 1 tail (interactive confirmation):
  python src/m4b_cleaner.py audiobook.m4b

  # Supply a pre-trimmed reference clip (RECOMMENDED for full-scan mode):
  python src/m4b_cleaner.py audiobook.m4b --sample author_note.wav

  # Dry run — see what would be cut without writing:
  python src/m4b_cleaner.py audiobook.m4b --sample note.wav --dry-run

  # Export matched segments as WAV for verification:
  python src/m4b_cleaner.py audiobook.m4b --sample note.wav --preview

  # Force full-file scan (auto-enabled when M4B has no chapter markers):
  python src/m4b_cleaner.py audiobook.m4b --sample note.wav --scan-full

  # Output as MP3:
  python src/m4b_cleaner.py audiobook.m4b --sample note.wav --format mp3

  # Loosen threshold if some notes are missed:
  python src/m4b_cleaner.py audiobook.m4b --sample note.wav --threshold 0.45

tip: In full-scan mode, trim your --sample to contain ONLY the author note.
     The cut duration equals the reference clip length.
""",
    )
    ap.add_argument("input", type=Path, help="Input .m4b file")
    ap.add_argument(
        "--sample", type=Path, default=None,
        help="Reference audio clip containing the author note (WAV/MP3/M4A/etc.)",
    )
    ap.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Output file path (default: <input>_cleaned.<format>)",
    )
    ap.add_argument(
        "--format", choices=["m4b", "mp3"], default="m4b",
        help="Output container/format (default: m4b)",
    )
    ap.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help=f"NCC match threshold 0–1 (default: {DEFAULT_THRESHOLD}). "
             "Lower catches more; higher is stricter.",
    )
    ap.add_argument(
        "--search-window", type=float, default=DEFAULT_SEARCH_WINDOW,
        metavar="SECS",
        help=f"[Chapter mode] Seconds from chapter end to search (default: {DEFAULT_SEARCH_WINDOW})",
    )
    ap.add_argument(
        "--scan-full", action="store_true",
        help="Force full-file scan (auto-enabled when M4B has ≤1 chapter marker)",
    )
    ap.add_argument(
        "--chunk-minutes", type=float, default=DEFAULT_CHUNK_MINUTES,
        metavar="MINS",
        help=f"[Full-scan] Chunk size in minutes (default: {DEFAULT_CHUNK_MINUTES})",
    )
    ap.add_argument(
        "--note-duration", type=float, default=None,
        metavar="SECS",
        help="[Full-scan] Override how many seconds to cut per match "
             "(default: length of --sample clip)",
    )
    ap.add_argument(
        "--dry-run", action="store_true",
        help="Detect and print cuts without writing output",
    )
    ap.add_argument(
        "--preview", action="store_true",
        help="Export matched segments to --preview-dir as WAV for manual verification",
    )
    ap.add_argument(
        "--preview-dir", type=Path, default=Path("previews"),
        metavar="DIR",
        help="Directory for preview clips (default: ./previews)",
    )
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()

    _check_tools()

    if not args.input.exists():
        sys.exit(f"Error: input file not found: {args.input}")

    # ── Probe ──────────────────────────────────────────────────────────────────
    print(f"Probing {args.input.name}…")
    probe = ffprobe_json(args.input)
    chapters = parse_chapters(probe)
    audio_info = parse_audio_info(probe)
    total_dur = float(probe.get("format", {}).get("duration", 0))

    print(
        f"  {len(chapters)} chapter(s)  |  "
        f"{int(total_dur//3600)}h {int((total_dur%3600)//60)}m  |  "
        f"{audio_info.sample_rate} Hz  {audio_info.channels}ch  "
        f"~{audio_info.bit_rate//1000} kbps\n"
    )

    # Decide mode: full-scan when forced, or when too few chapter markers for a long file
    use_full_scan = args.scan_full or (
        len(chapters) <= 1 and total_dur > FULL_SCAN_AUTO_THRESHOLD_MIN * 60
    )

    if use_full_scan and not args.scan_full:
        print(
            "NOTE: Only 1 chapter marker found in a long file — the M4B has no\n"
            "      embedded chapter markers. Switching to full-file scan mode.\n"
            "      This will search the entire audio for every occurrence of the note.\n"
        )

    with tempfile.TemporaryDirectory(prefix="m4bclean_") as _tmp:
        tmp = Path(_tmp)
        ref_wav = tmp / "reference.wav"

        # ── Acquire reference ──────────────────────────────────────────────────
        if args.sample:
            if not args.sample.exists():
                sys.exit(f"Error: sample file not found: {args.sample}")
            print(f"Loading reference: {args.sample}")
            extract_wav(args.sample, ref_wav, ar=SR_MATCH, ac=1)
        else:
            if use_full_scan:
                print(
                    "Extracting last 55s of the file as candidate reference…\n"
                    "TIP: For full-scan mode, best results come from a --sample\n"
                    "     trimmed to contain ONLY the author note.\n"
                )
                cand_start = max(0.0, total_dur - CANDIDATE_DURATION)
                cand_end = total_dur
            else:
                print(
                    f"No --sample given. Extracting last {CANDIDATE_DURATION:.0f}s "
                    f"of chapter 1 as candidate…"
                )
                cand_start = max(chapters[0].start, chapters[0].end - CANDIDATE_DURATION)
                cand_end = chapters[0].end

            cand_wav = tmp / "candidate.wav"
            extract_wav(args.input, cand_wav, start=cand_start, end=cand_end)
            extract_wav(cand_wav, ref_wav, ar=SR_MATCH, ac=1)

            saved = Path("candidate_sample.wav")
            shutil.copy(cand_wav, saved)
            print(
                f"Saved candidate clip → {saved.resolve()}\n"
                f"  Time range: {_ts(cand_start)} → {_ts(cand_end)}\n"
                f"\nListen to 'candidate_sample.wav'. The author note should be\n"
                f"near the END of the clip.\n"
                f"If the clip has story audio before the note, trim it and re-run:\n"
                f"  --sample <trimmed_note_only.wav>\n"
            )
            try:
                ans = input("Use this candidate as the reference? [Y/n]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = ""
            if ans == "n":
                sys.exit(
                    "\nAborted. Trim the clip to just the author note, then:\n"
                    f"  python {sys.argv[0]} {args.input} --sample trimmed_note.wav"
                )

        reference = load_wav_mono(ref_wav)
        ref_dur = len(reference) / SR_MATCH
        note_dur = args.note_duration if args.note_duration else ref_dur
        print(f"Reference: {ref_dur:.1f}s  |  Cut duration: {note_dur:.1f}s\n")

        # ══════════════════════════════════════════════════════════════════════
        # FULL-SCAN MODE
        # ══════════════════════════════════════════════════════════════════════
        if use_full_scan:
            print(
                f"Scanning full file ({total_dur/3600:.1f}h) in "
                f"{args.chunk_minutes:.0f}-minute chunks…"
            )
            matches = scan_full_file(
                args.input, reference, args.threshold, total_dur,
                tmp, args.chunk_minutes,
            )

            print(f"\nFound {len(matches)} occurrence(s).\n")

            if not matches:
                print(
                    "No author notes detected.\n"
                    "Try lowering --threshold (e.g. --threshold 0.40) or\n"
                    "supply a cleaner --sample clip."
                )
                return

            if args.preview:
                print(f"Exporting preview clips → {args.preview_dir}/")
                export_previews_from_matches(
                    args.input, matches, note_dur, total_dur, args.preview_dir
                )
                print()

            if args.dry_run:
                print("Cuts that would be made (--dry-run, no output written):")
                for i, t in enumerate(matches):
                    cut_end = min(total_dur, t + note_dur)
                    print(
                        f"  [{i+1:>3}]  cut {_ts(t)} → {_ts(cut_end)}"
                        f"  ({cut_end - t:.1f}s)"
                    )
                print(
                    f"\nWould remove {len(matches) * note_dur:.1f}s total "
                    f"across {len(matches)} occurrence(s)."
                )
                return

            segs = keep_segments_from_matches(matches, note_dur, total_dur)
            # No chapter markers to retime — output has no chapter entries
            ch_times: list[tuple[str, float, float]] = []

            out_path = args.output or (
                args.input.parent / f"{args.input.stem}_cleaned.{args.format}"
            )
            print(
                f"Assembling {len(segs)} segment(s) → {out_path.name}\n"
                f"  (removing {len(matches)} author note(s) × ~{note_dur:.0f}s each)"
            )
            build_output(
                args.input, segs, ch_times, probe, audio_info, out_path, args.format, tmp
            )
            total_removed = len(matches) * note_dur
            print(
                f"\nDone → {out_path.resolve()}\n"
                f"Removed ~{total_removed:.0f}s across {len(matches)} occurrence(s)."
            )

        # ══════════════════════════════════════════════════════════════════════
        # CHAPTER MODE
        # ══════════════════════════════════════════════════════════════════════
        else:
            if not chapters:
                sys.exit(
                    "Error: no chapter markers found.\n"
                    "Use --scan-full to search the entire file instead."
                )

            print("Scanning chapter tails…")
            cuts = detect_cuts(
                args.input, chapters, reference,
                args.search_window, args.threshold, tmp,
            )

            n_matched = len(cuts)
            print(f"\n{n_matched}/{len(chapters)} chapters matched.\n")

            if not cuts:
                print("No author notes detected. Nothing to cut.")
                return

            if args.preview:
                print(f"Exporting preview clips → {args.preview_dir}/")
                export_previews(args.input, chapters, cuts, args.preview_dir)
                print()

            if args.dry_run:
                print("Cuts that would be made (--dry-run, no output written):")
                total_removed = 0.0
                for i, note_start in sorted(cuts.items()):
                    ch = chapters[i]
                    removed = ch.end - note_start
                    total_removed += removed
                    print(
                        f"  ch {i+1:>3} ({ch.title[:40]}) : "
                        f"cut {_ts(note_start)} → {_ts(ch.end)}  ({removed:.1f}s)"
                    )
                print(
                    f"\nWould remove {total_removed:.1f}s total "
                    f"across {n_matched} chapter(s)."
                )
                return

            segs = keep_segments(chapters, cuts)
            ch_times = retime_chapters(chapters, cuts, segs)

            out_path = args.output or (
                args.input.parent / f"{args.input.stem}_cleaned.{args.format}"
            )
            print(
                f"Assembling {len(segs)} segment(s) → {out_path.name}  "
                f"(cutting {n_matched} author note(s))"
            )
            build_output(
                args.input, segs, ch_times, probe, audio_info, out_path, args.format, tmp
            )
            total_removed = sum(chapters[i].end - t for i, t in cuts.items())
            print(
                f"\nDone → {out_path.resolve()}\n"
                f"Removed ~{total_removed:.1f}s across {n_matched} chapter(s)."
            )


if __name__ == "__main__":
    main()

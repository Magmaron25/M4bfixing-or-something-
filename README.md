# m4b-cleaner

A local Python CLI tool that removes a repeating spoken author's note from every chapter of an M4B audiobook.

It uses **normalized cross-correlation** (NCC) fingerprinting to locate each occurrence in the tail of each chapter — tolerating minor silence padding and small timing offsets — then reassembles the file with accurate chapter markers.

---

## How it works

1. Reads chapter markers from the M4B via `ffprobe`.
2. Takes a reference audio clip of the author note (you supply one, or the tool auto-extracts a candidate from the end of chapter 1 for your confirmation).
3. Downsamples the reference and each chapter-tail search window to 8 kHz mono.
4. Computes zero-mean NCC across the search window; a peak above the threshold marks a match.
5. Cuts from the match point to the chapter boundary, adjusts all chapter timestamps, and re-encodes the output.

---

## Requirements

### Python 3.10+

```bash
pip install -r requirements.txt
```

### ffmpeg + ffprobe

| Platform | Install command |
|---|---|
| macOS (Homebrew) | `brew install ffmpeg` |
| Ubuntu / Debian | `sudo apt install ffmpeg` |
| Fedora / RHEL | `sudo dnf install ffmpeg` |
| Windows | Download a build from <https://ffmpeg.org/download.html>, unzip, and add the `bin/` folder to your `PATH`. |

Verify with: `ffmpeg -version`

---

## Install

```bash
git clone https://github.com/YOUR_USERNAME/m4b-cleaner.git
cd m4b-cleaner

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

### 1 — Let the tool propose a candidate (interactive)

```bash
python src/m4b_cleaner.py audiobook.m4b
```

The tool extracts the last ~55 seconds of chapter 1 as `candidate_sample.wav`. Listen to it, confirm it contains the author note, and press Enter. The tool then uses that clip as its reference and scans every chapter.

> **Tip:** If the candidate clip starts with story audio before the note begins, trim it to contain _only_ the note and re-run with `--sample`.

### 2 — Supply your own reference clip

Trim a clean copy of just the author note (any format ffmpeg can read: WAV, MP3, M4A, …):

```bash
python src/m4b_cleaner.py audiobook.m4b --sample author_note.wav
```

### 3 — Dry run first (recommended)

Check what would be cut before writing anything:

```bash
python src/m4b_cleaner.py audiobook.m4b --sample author_note.wav --dry-run
```

### 4 — Verify matches with preview clips

Export a short WAV around each detected match point so you can listen and confirm:

```bash
python src/m4b_cleaner.py audiobook.m4b --sample author_note.wav --preview
# clips land in ./previews/ch001_match.wav, ch002_match.wav, …
```

### 5 — Run the full clean

```bash
# Output: audiobook_cleaned.m4b (default)
python src/m4b_cleaner.py audiobook.m4b --sample author_note.wav

# Output as MP3
python src/m4b_cleaner.py audiobook.m4b --sample author_note.wav --format mp3

# Explicit output path
python src/m4b_cleaner.py audiobook.m4b --sample author_note.wav -o clean.m4b
```

---

## All options

| Flag | Default | Description |
|---|---|---|
| `input` | _(required)_ | Input `.m4b` file |
| `--sample PATH` | auto | Reference audio clip (the author note only) |
| `--output / -o PATH` | `<input>_cleaned.<fmt>` | Output file path |
| `--format [m4b\|mp3]` | `m4b` | Output format |
| `--threshold FLOAT` | `0.55` | NCC match threshold (0 – 1). Lower = more matches; higher = stricter. |
| `--search-window SECS` | `90` | Seconds from chapter end to search in each chapter |
| `--dry-run` | off | Print detected cuts without writing output |
| `--preview` | off | Export matched segments to `--preview-dir` as WAV |
| `--preview-dir DIR` | `./previews` | Directory for preview clips |

---

## Tuning tips

| Symptom | Fix |
|---|---|
| Some notes are missed | Lower `--threshold` (e.g. `0.45`) |
| False positives (non-note audio cut) | Raise `--threshold` (e.g. `0.65`) or supply a tighter `--sample` |
| Notes at the very start of a chapter | Increase `--search-window` |
| First chapter has no note | Normal — the tool still processes it without cutting anything |

---

## Output details

- All chapter markers are preserved and their timestamps are shifted to account for the removed audio.
- Global metadata (title, author, cover art, etc.) is carried over from the source file.
- The output is re-encoded once (AAC for M4B, LAME MP3 for MP3) at the original bitrate.

---

## License

MIT

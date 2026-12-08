# Offline Music Recognizer

A desktop application that identifies a music track from a short audio fragment, entirely offline, with no cloud service or internet connection.

This was my Bachelor's thesis project in Computer Engineering at Igor Sikorsky Kyiv Polytechnic Institute (2025). The full thesis with analysis and the defence presentation are in [`docs/`](docs/), both in Ukrainian; an English abstract is included below.

![Recognition result with spectrogram](docs/screenshots/spectrogram_1.jpg)

| Query vs. matched track | Waveform |
|---|---|
| ![Spectrogram comparison](docs/screenshots/spectrogram_2.jpg) | ![Waveform](docs/screenshots/waveform.jpg) |

## Features

- **Recognition from a short fragment**: load a `.wav`, `.mp3` or `.flac` clip and get the best-matching track with its L2 distance and a confidence level
- **Robust to distortion**: works with background noise and, to a lesser degree, with phone-quality recordings and changes in pitch or tempo (see [Results](#results))
- **Local vector database**: track fingerprints are stored in a [FAISS](https://github.com/facebookresearch/faiss) index, so lookups are fast and need no network
- **Database management from the GUI**: add or remove tracks without rebuilding the index by hand
- **Visual analysis**: spectrogram, waveform, per-segment L2 distance plot, and a side-by-side spectrogram comparison of the query and the matched track
- **Automated testing**: scripts that generate distorted variants of test clips and measure recognition accuracy

## How it works

```
audio file ──► preprocessing ──► sliding windows ──► feature vectors ──► FAISS search ──► voting ──► result
```

1. **Preprocessing** (`enhance_audio`): amplitude normalization, silence trimming, 80–8000 Hz band-pass filter, Wiener denoising, Savitzky–Golay smoothing and removal of low-energy edges.
2. **Windowing**: the signal is split into overlapping windows (60% of the clip length, clamped to 3–15 s, with 50% overlap). Each track in the database is indexed as several windows, so a fragment from any part of the song can match.
3. **Feature extraction** (`extract_robust_features`): each window becomes a 477-dimensional vector combining
   - Constant-Q transform (60 bins)
   - Chroma CQT, mean and standard deviation (12 + 12)
   - Spectral contrast (7)
   - Spectral roll-off and zero-crossing rate (1 + 1)
   - Tempogram (384)

   Each block is z-normalized, and the full vector is L2-normalized.
4. **Search**: every query window is matched against the FAISS `IndexFlatL2` index (top 3 neighbours).
5. **Voting**: candidates are scored by how often they appear, their average distance, and how consistently they match across time windows. If the best candidate's average distance is above `0.35`, the result is "no match".

## Project structure

```
├── music_app.py        # Tkinter GUI (entry point)
├── music_core.py       # Audio processing, feature extraction, FAISS index, recognition
├── generate_tests.py   # Generates distorted test variants from test_fragments/
├── run_tests.py        # Runs recognition on a test folder and prints a results table
├── requirements.txt
├── docs/
│   ├── thesis_uk.pdf        # Full thesis (Ukrainian)
│   └── presentation_uk.pdf  # Defence slides (Ukrainian)
├── tracks/             # Your reference tracks (not included, see below)
└── test_fragments/     # Short clips for testing (not included, see below)
```

Generated at runtime (not in the repository): `faiss_index.bin`, `faiss_meta.pkl`, `test_variants/`.

## Getting started

### Requirements

- Python 3.9 or newer
- The packages in `requirements.txt`

```bash
git clone https://github.com/dJg-jpeg/AudioRecogniser.git
cd AudioRecogniser
pip install -r requirements.txt
```

### Add your music

Audio files are **not included** in this repository for copyright reasons.

1. Put full reference tracks (`.mp3`, `.wav` or `.flac`) into `tracks/`. The file name is used as the track name, e.g. `Artist - Title.mp3`.
2. For testing, put short clips (10–30 s) cut from those tracks into `test_fragments/` as `.mp3` files.

### Run the app

```bash
python music_app.py
```

On first launch the app builds the FAISS index from everything in `tracks/`. This can take a while; later launches load the saved index.

In the GUI:
- **Розпізнати пісню** (Recognize): choose an audio clip to identify
- **Додати трек у базу** (Add track): copy a track into `tracks/` and index it
- **Видалити трек з бази** (Delete track): remove a track from the index. **This also deletes the audio file from `tracks/`.**
- **Змінити тему** (Toggle theme): switch between light and dark mode

The interface is in Ukrainian.

> If you add or remove files in `tracks/` manually, delete `faiss_index.bin` and `faiss_meta.pkl` so the index is rebuilt on the next launch.

## Testing

**1. Generate distorted variants**

```bash
python generate_tests.py
```

For every clip in `test_fragments/` this creates seven versions in `test_variants/`:

| Variant | What it simulates |
|---|---|
| `original` | unchanged clip |
| `noise` | added white noise |
| `pitch_up` / `pitch_down` | pitch shifted by ±2 semitones |
| `faster` / `slower` | tempo changed by ±10% (phase vocoder) |
| `phone` | 300–3400 Hz band-pass, like a phone line |

**2. Run recognition on them**

```bash
python run_tests.py
```

This prints a table with the recognized track, its L2 distance and a status for every file in `test_variants/`. To test the clean fragments instead, change `TEST_DIR` at the top of the script to `"test_fragments"`.

## Results

Tested with a database of 10 tracks across different genres (metal, rock, electronic, hip-hop, funk) and 70 test clips, 10 fragments with 7 variants each:

| Variant | Correctly recognized |
|---|---|
| Original | 10 / 10 |
| Background noise | 10 / 10 |
| Faster (+10%) | 7 / 10 |
| Slower (−10%) | 7 / 10 |
| Pitch up (+2 semitones) | 7 / 10 |
| Pitch down (−2 semitones) | 6 / 10 |
| Phone quality | 6 / 10 |
| **Total** | **53 / 70 (≈76%)** |

The system is reliable on clean and noisy recordings. Pitch, tempo and bandwidth changes are harder, because the features describe the overall spectral and tonal character of each window rather than exact time-aligned peaks.

## Limitations and possible improvements

- Uses window-level aggregate features rather than landmark hashing (the approach behind Shazam). Adding peak-pair fingerprints should make it much more robust to pitch and tempo changes.
- `IndexFlatL2` is an exact brute-force search. It is fine for a small library; for thousands of tracks an approximate index (IVF, HNSW) would be faster.
- Tested on a small dataset; a larger benchmark would give a more reliable accuracy estimate.
- Possible next steps from the thesis: a cross-platform or web version, deployment on mobile or embedded devices, and richer track metadata (artist, genre, cover art).

## Thesis

**Title:** Computer system for music recognition (Комп'ютерна система розпізнавання музикального ряду)
**Programme:** 123 Computer Engineering, Systems Programming and Specialized Computer Systems
**Language:** Ukrainian, about 49 pages, 30 figures, 4 appendices
**Files:** [`docs/thesis_uk.pdf`](docs/thesis_uk.pdf) (full text), [`docs/presentation_uk.pdf`](docs/presentation_uk.pdf) (defence slides)

**Abstract.** The thesis describes the design and implementation of a computer system that recognizes audio files from a short fragment and is delivered as a desktop application. The work covers an analysis of existing audio recognition systems and audio fingerprinting technologies, software requirements and architecture, algorithms for audio processing and spectral feature extraction, a vector database of tracks with a matching mechanism, a graphical user interface, and testing on an applied dataset with accuracy evaluation. Because recognition runs without an internet connection, the system can be adapted for mobile or embedded use.

## Tech stack

Python · librosa · FAISS · NumPy · SciPy · Matplotlib · Tkinter · soundfile · tabulate

## Author

Volodymyr Labazov · [LinkedIn](https://www.linkedin.com/in/volodymyr-labazov)

# Automatic Subtitle Generation for Music Videos

This project generates English subtitles for Portuguese music videos using speech recognition and translation techniques.

Two different processing pipelines are implemented for comparison.

---

# Requirements

- Python version 3.10 installed


# Installation

Clone the repository:

```
git clone https://github.com/your-repository/project-name.git
cd project-name
```

Create a virtual environment:

```
python -m venv venv
```

Activate the environment.

Windows:

```
venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# Running the Project

Place a video file inside the `videos` folder.

Example:

```
videos/garota_de_ipanema.mp4
```

Run one of the pipelines below.

---

# Pipeline 1 — Whisper Transcription + Whisper Translation

Run:

```
python main_whisper_translate.py
```

Execution pipeline:

```
Video
↓
Extract audio
↓
Vocal separation (Demucs)
↓
Whisper transcription + translation
↓
Generate translated SRT
↓
Render final video with subtitles
```

Output:

```
output/video_translated.srt
output/video_legendado.mp4
```

---

# Pipeline 2 — Whisper Transcription + Google Translate

Run:

```
python main_whisper_google_translate.py
```

Execution pipeline:

```
Video
↓
Extract audio
↓
Vocal separation (Demucs)
↓
Whisper transcription (Portuguese)
↓
Google Translate (Portuguese → English)
↓
Generate translated SRT
↓
Render final video with subtitles
```

Output:

```
output/video_translated.srt
output/video_legendado.mp4
```

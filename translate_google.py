import whisper
import moviepy.editor as mp
import cv2
import numpy as np
import os
import torch
import subprocess
from PIL import Image, ImageDraw, ImageFont
from googletrans import Translator


translator = Translator()


def extract_audio(video_path, audio_path):

    print("Extraindo áudio do vídeo...")

    clip = mp.VideoFileClip(video_path)
    clip.audio.write_audiofile(audio_path)
    clip.close()


def separate_vocals(audio_path):

    print("Separando voz da música (Demucs)...")

    subprocess.run(["demucs", "--two-stems=vocals", audio_path])

    base = os.path.splitext(os.path.basename(audio_path))[0]

    vocal_path = os.path.join("separated", "htdemucs", base, "vocals.wav")

    return vocal_path


def transcribe_audio(audio_path, model_name="small"):

    print("Transcrevendo áudio com Whisper...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = whisper.load_model(model_name).to(device)

    result = model.transcribe(
        audio_path, task="transcribe", language="pt", verbose=True
    )

    return result["segments"]


def translate_segments(segments):

    print("Traduzindo texto com Google Translate...")

    translated_segments = []

    for seg in segments:

        text_pt = seg["text"].strip()

        translation = translator.translate(text_pt, src="pt", dest="en")

        translated_segments.append(
            {"start": seg["start"], "end": seg["end"], "text": translation.text}
        )

    return translated_segments


def write_srt(segments, srt_path):

    print("Gerando arquivo SRT...")

    def format_timestamp(seconds):

        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds - int(seconds)) * 1000)

        return f"{h:02}:{m:02}:{s:02},{ms:03}"

    with open(srt_path, "w", encoding="utf-8") as f:

        for i, seg in enumerate(segments, 1):

            start = format_timestamp(seg["start"])
            end = format_timestamp(seg["end"])
            text = seg["text"].strip()

            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")


def create_video_with_subtitles(video_path, segments, output_path):

    print("Renderizando vídeo com legendas...")

    temp_video = "temp_video.mp4"

    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(temp_video, fourcc, fps, (width, height))

    video = mp.VideoFileClip(video_path)
    audio = video.audio

    frame_count = 0

    try:
        font = ImageFont.truetype("arial.ttf", int(height * 0.04))
    except:
        font = ImageFont.load_default()

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        current_time = frame_count / fps

        current_text = ""

        for seg in segments:

            if seg["start"] <= current_time <= seg["end"]:
                current_text = seg["text"]
                break

        if current_text:

            pil_im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            draw = ImageDraw.Draw(pil_im)

            bbox = draw.textbbox((0, 0), current_text, font=font)

            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]

            x = (width - text_width) // 2
            y = height - text_height - 60

            draw.rectangle(
                [x - 20, y - 10, x + text_width + 20, y + text_height + 10],
                fill=(0, 0, 0),
            )

            draw.text((x, y), current_text, font=font, fill=(255, 255, 128))

            frame = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)

        out.write(frame)

        frame_count += 1

        if frame_count % 60 == 0:

            progress = (frame_count / total_frames) * 100

            print(f"Progresso: {progress:.1f}%")

    cap.release()
    out.release()

    print("Adicionando áudio final...")

    final_video = mp.VideoFileClip(temp_video)
    final_video = final_video.set_audio(audio)

    final_video.write_videofile(output_path, codec="libx264", audio_codec="aac")

    os.remove(temp_video)

    video.close()
    final_video.close()


def main(video_path):

    temp_audio = "temp_audio.wav"

    output_dir = "output/pipeline2_whisper_transcribe_google"
    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(video_path))[0]

    srt_path = os.path.join(output_dir, base_name + "_translated.srt")
    output_video = os.path.join(output_dir, base_name + "_legendado.mp4")

    extract_audio(video_path, temp_audio)

    vocal_audio = separate_vocals(temp_audio)

    segments_pt = transcribe_audio(vocal_audio)

    segments_en = translate_segments(segments_pt)

    write_srt(segments_en, srt_path)

    create_video_with_subtitles(video_path, segments_en, output_video)

    os.remove(temp_audio)

    print("SRT gerado em:", srt_path)
    print("Vídeo gerado em:", output_video)


if __name__ == "__main__":

    video_path = "videos/garota_de_ipanema.mp4"

    main(video_path)

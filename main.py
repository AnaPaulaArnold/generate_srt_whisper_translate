import whisper
import moviepy.editor as mp
import cv2
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont
from moviepy.editor import AudioFileClip

def extract_audio(video_path, audio_path):
	clip = mp.VideoFileClip(video_path)
	clip.audio.write_audiofile(audio_path)


def get_audio_duration(audio_path):
    clip = AudioFileClip(audio_path)
    duration = clip.duration  # em segundos
    clip.close()
    return duration


def translate_audio_with_music_cues(audio_path, model_name="large-v2", silence_threshold=2.0):
    """
    Transcreve o áudio, traduz para inglês e adiciona indicações de partes instrumentais.
    """
    model = whisper.load_model(model_name)

    result = model.transcribe(
        audio_path,
        task="translate",   # traduz para inglês
        language="pt",
        condition_on_previous_text=True
    )

    segments = result["segments"]
    duration = get_audio_duration(audio_path)
    final_segments = []
    last_end = 0.0
    index = 1

    for seg in segments:
        start = seg["start"]
        end = seg["end"]
        text = seg["text"].strip()

        # Trecho instrumental se houver silêncio maior que o limite
        if start - last_end >= silence_threshold:
            final_segments.append({
                "index": index,
                "start": last_end,
                "end": start,
                "text": "♪ Instrumental music ♪"
            })
            index += 1

        # Trecho cantado com nota musical
        final_segments.append({
            "index": index,
            "start": start,
            "end": end,
            "text": f"♪ {text} ♪"
        })
        index += 1
        last_end = end

    # Verifica final do áudio
    if duration - last_end >= silence_threshold:
        final_segments.append({
            "index": index,
            "start": last_end,
            "end": duration,
            "text": "♪ Instrumental music ♪"
        })

    return final_segments

def write_srt(segments, srt_path):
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
    print("Gerando vídeo com legendas...")
    temp_video = "temp_video_output.mp4"
    
    # Abrir o vídeo original
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Configurar o writer do vídeo de saída
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_video, fourcc, fps, (width, height))
    
    # Extrair áudio original
    video = mp.VideoFileClip(video_path)
    audio = video.audio
    
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        current_time = frame_count / fps
        
        # Procurar legenda atual
        current_text = ""
        for seg in segments:
            if seg["start"] <= current_time <= seg["end"]:
                current_text = seg["text"].strip()
                break
        
        if current_text:
            # Converter frame para RGB e criar imagem PIL
            pil_im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_im)

            # Fonte (ajuste o tamanho conforme resolução)
            font_size = int(height * 0.045)  # ~4,5% da altura do vídeo
            font = ImageFont.truetype("arial.ttf", font_size)

            # Calcular posição e tamanho do texto
            text_bbox = draw.textbbox((0, 0), current_text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            text_x = (width - text_width) // 2
            text_y = height - text_height - 60

            # Criar camada separada para o fundo preto translúcido
            overlay = Image.new('RGBA', pil_im.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)

            # Fundo preto com 70% de opacidade
            overlay_draw.rectangle(
                [text_x - 20, text_y - 10, text_x + text_width + 20, text_y + text_height + 10],
                fill=(0, 0, 0, 178)
            )

            # Combinar o fundo com o frame original
            pil_im = Image.alpha_composite(pil_im.convert("RGBA"), overlay)

            # Novo draw para texto com contorno
            draw = ImageDraw.Draw(pil_im)

            # Contorno preto (4 direções)
            for dx, dy in [(-2,0), (2,0), (0,-2), (0,2)]:
                draw.text((text_x + dx, text_y + dy), current_text, font=font, fill=(0, 0, 0))

            # Texto amarelo-claro
            draw.text((text_x, text_y), current_text, font=font, fill=(255, 255, 128))

            # Converter de volta para OpenCV (BGR)
            frame = cv2.cvtColor(np.array(pil_im.convert("RGB")), cv2.COLOR_RGB2BGR)

        
        out.write(frame)
        frame_count += 1
        
        # Mostrar progresso
        if frame_count % 30 == 0:
            print(f"Progresso: {frame_count}/{total_frames} frames ({(frame_count/total_frames)*100:.1f}%)")
    
    # Liberar recursos
    cap.release()
    out.release()
    
    # Adicionar áudio ao vídeo final
    print("Adicionando áudio ao vídeo...")
    final_video = mp.VideoFileClip(temp_video)
    final_video = final_video.set_audio(audio)
    final_video.write_videofile(output_path, codec='libx264', audio_codec='aac')
    
    # Limpar arquivos temporários
    os.remove(temp_video)
    video.close()
    final_video.close()

def main(video_path, srt_path, temp_audio="temp_audio.wav", model_name="medium"):
	print("Extraindo áudio...")
	extract_audio(video_path, temp_audio)
	
	print("Transcrevendo áudio com Whisper...")
	segments = translate_audio_with_music_cues(temp_audio, model_name)
	
	print("Gerando arquivo SRT...")
	write_srt(segments, srt_path)
	
	output_video = video_path.rsplit(".", 1)[0] + "_legendado.mp4"
	create_video_with_subtitles(video_path, segments, output_video)
	
	os.remove(temp_audio)
	print(f"Arquivo SRT gerado em: {srt_path}")
	print(f"Vídeo com legendas gerado em: {output_video}")

if __name__ == "__main__":
	video_path = "videos/garota_de_ipanema.mp4"
	srt_path = "saida.srt"
	main(video_path, srt_path)

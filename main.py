import os

# Importa os módulos dos scripts
import translate_google
import translate_whisper

VIDEOS = {
    "music": "videos/garota_de_ipanema.mp4",
    "video": "videos/apple_introduces_iphone_2007.mp4",
}

PIPELINES = [
    ("pipeline1_whisper_translate", translate_whisper),
    ("pipeline2_whisper_transcribe_google", translate_google),
]

OUTPUT_DIR = "output"


def run_pipeline(pipeline_name, module, video_type):
    video_path = VIDEOS[video_type]
    # Ajusta o output_dir para cada tipo
    out_dir = os.path.join(OUTPUT_DIR, pipeline_name, video_type)
    os.makedirs(out_dir, exist_ok=True)
    # Chama a main do módulo, sobrescrevendo o output_dir temporariamente
    orig_output = getattr(module, "output_dir", None)
    module.output_dir = out_dir
    module.main(video_path)
    if orig_output is not None:
        module.output_dir = orig_output


def main():
    print("Escolha o teste a rodar:")
    print("1 - Rodar tudo (música e vídeo)")
    print("2 - Rodar somente música")
    print("3 - Rodar somente vídeo apple")
    opcao = input("Digite o número da opção: ").strip()

    if opcao == "1":
        tipos = ["music", "video"]
    elif opcao == "2":
        tipos = ["music"]
    elif opcao == "3":
        tipos = ["video"]
    else:
        print("Opção inválida.")
        return

    for tipo in tipos:
        for pipeline_name, module in PIPELINES:
            print(f"\nRodando {pipeline_name} para {tipo}...")
            run_pipeline(pipeline_name, module, tipo)
            print(f"Concluído {pipeline_name} para {tipo}.")


if __name__ == "__main__":
    main()

import srt
import jiwer
from nltk.translate.bleu_score import sentence_bleu
from nltk.translate.meteor_score import meteor_score
from sacrebleu.metrics import CHRF


def load_srt_text(path):
    with open(path, "r", encoding="utf-8") as f:
        subtitles = list(srt.parse(f.read()))

    text = " ".join([sub.content for sub in subtitles])
    return text.lower()


def compute_wer(reference, hypothesis):
    return jiwer.wer(reference, hypothesis)


def compute_bleu(reference, hypothesis):
    ref_tokens = reference.split()
    hyp_tokens = hypothesis.split()
    return sentence_bleu([ref_tokens], hyp_tokens)


def compute_meteor(reference, hypothesis):
    return meteor_score([reference.split()], hypothesis.split())


def compute_chrf(reference, hypothesis):
    chrf = CHRF()
    return chrf.sentence_score(hypothesis, [reference]).score


def compare(pipeline1_srt, pipeline2_srt, reference_srt, time1, time2):

    ref_text = load_srt_text(reference_srt)
    p1_text = load_srt_text(pipeline1_srt)
    p2_text = load_srt_text(pipeline2_srt)

    wer1 = compute_wer(ref_text, p1_text)
    wer2 = compute_wer(ref_text, p2_text)

    bleu1 = compute_bleu(ref_text, p1_text)
    bleu2 = compute_bleu(ref_text, p2_text)

    meteor1 = compute_meteor(ref_text, p1_text)
    meteor2 = compute_meteor(ref_text, p2_text)

    chrf1 = compute_chrf(ref_text, p1_text)
    chrf2 = compute_chrf(ref_text, p2_text)

    print("\n=== Comparison Results ===\n")

    print(f"{'Metric':<20}{'Pipeline1':<15}{'Pipeline2':<15}")
    print("-" * 50)

    print(f"{'WER':<20}{wer1:<15.3f}{wer2:<15.3f}")
    print(f"{'BLEU':<20}{bleu1:<15.3f}{bleu2:<15.3f}")
    print(f"{'METEOR':<20}{meteor1:<15.3f}{meteor2:<15.3f}")
    print(f"{'ChrF':<20}{chrf1:<15.3f}{chrf2:<15.3f}")
    print(f"{'Execution Time (s)':<20}{time1:<15}{time2:<15}")


if __name__ == "__main__":

    pipeline1_srt = "output/pipeline1_whisper_translate/garota_de_ipanema.srt"
    pipeline2_srt = (
        "output/pipeline2_whisper_transcribe_google/garota_de_ipanema_translated.srt"
    )
    reference_srt = "reference/garota_ipanema_sub_en.srt"
    execution_time_pipeline1 = 82
    execution_time_pipeline2 = 95

    compare(
        pipeline1_srt,
        pipeline2_srt,
        reference_srt,
        execution_time_pipeline1,
        execution_time_pipeline2,
    )

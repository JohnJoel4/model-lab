"""From the article https://www.johnmota.com/blogs/whisper-vs-wav2vec2-tested"""
import jiwer

truth = "kaliko hesitated"
print(jiwer.wer(truth, "calaccio has succeeded"))  # 1.5: more mistakes than words spoken
print(jiwer.wer(truth, "calago hesitated"))        # 0.5: one word of two

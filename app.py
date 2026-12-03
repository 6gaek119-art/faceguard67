"""웹 화면 버전 (내 PC 또는 Hugging Face Spaces 에서 실행).

실행: python app.py  → 브라우저에서 http://127.0.0.1:7860
"""
import gradio as gr

from faceguard.cli import verdict
from faceguard.core import Protector

LABELS = {"약하게 (티 거의 안 남)": "low", "보통 (추천)": "medium", "강하게 (보호 최대)": "high"}
_protector = None


def run(img, label, progress=gr.Progress()):
    global _protector
    if img is None:
        raise gr.Error("사진을 먼저 올려 주세요.")
    if _protector is None:
        progress(0, desc="모델 불러오는 중...")
        _protector = Protector()
    result, faces = _protector.protect(
        img, LABELS[label], progress=lambda i, n: progress(i / n, desc="보호 노이즈 생성 중")
    )
    if not faces:
        return None, "얼굴을 찾지 못했어요. 얼굴이 정면으로 잘 보이는 사진으로 다시 시도해 주세요."
    lines = [f"얼굴 {len(faces)}개를 보호했어요. (유사도는 낮을수록 보호가 강함)"]
    for i, r in enumerate(faces, 1):
        lines.append(f"얼굴 {i}: 원본과의 유사도 {r.similarity_after:.2f} - {verdict(r.similarity_after)}")
    lines.append("※ 반드시 PNG 그대로 올려 주세요. 다시 JPG로 저장하거나 필터를 입히면 효과가 약해져요.")
    return result, "\n".join(lines)


with gr.Blocks(title="FaceGuard - 딥페이크 방지 사진 보호") as demo:
    gr.Markdown(
        "# FaceGuard\n"
        "SNS에 올리기 전에 사진 속 얼굴에 눈에 거의 안 보이는 보호 노이즈를 넣어, "
        "AI가 얼굴을 학습하거나 합성하기 어렵게 만듭니다.\n\n"
        "**본인 사진 또는 동의를 받은 사진에만 사용하세요.** 완벽한 방어는 아니며, 위험을 낮추는 도구입니다."
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="원본 사진")
            level = gr.Radio(list(LABELS), value="보통 (추천)", label="보호 강도")
            btn = gr.Button("보호하기", variant="primary")
        with gr.Column():
            out = gr.Image(type="pil", format="png", label="보호된 사진 (PNG로 저장)")
            info = gr.Textbox(label="결과", lines=5)
    btn.click(run, [inp, level], [out, info])

if __name__ == "__main__":
    demo.queue().launch()

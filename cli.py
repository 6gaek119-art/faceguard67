"""명령줄 실행: python -m faceguard 사진.jpg 폴더/ -s medium"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

from .core import PRESETS, Protector

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def verdict(sim: float) -> str:
    if sim < 0.3:
        return "강하게 보호됨"
    if sim < 0.5:
        return "보호됨"
    return "약함 - 강도를 올려 보세요"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="faceguard", description="사진 속 얼굴에 딥페이크 방지 보호 노이즈를 넣습니다.")
    ap.add_argument("inputs", nargs="+", help="이미지 파일 또는 폴더")
    ap.add_argument("-o", "--out-dir", default="protected", help="결과 저장 폴더 (기본: protected)")
    ap.add_argument("-s", "--strength", choices=list(PRESETS), default="medium", help="보호 강도")
    ap.add_argument("--max-side", type=int, default=2048, help="긴 변 최대 픽셀 (기본 2048)")
    a = ap.parse_args(argv)

    files = []
    for p in map(Path, a.inputs):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
        elif p.is_file():
            files.append(p)
        else:
            print(f"건너뜀(파일 없음): {p}", file=sys.stderr)
    if not files:
        ap.error("처리할 이미지가 없습니다.")

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print("모델 불러오는 중... (처음 한 번은 가중치를 내려받습니다)")
    pr = Protector()
    print(f"장치: {pr.device}")

    for f in files:
        try:
            img = Image.open(f)
        except Exception as e:  # noqa: BLE001
            print(f"[{f.name}] 열 수 없음: {e}", file=sys.stderr)
            continue
        result, faces = pr.protect(img, a.strength, max_side=a.max_side)
        if not faces:
            print(f"[{f.name}] 얼굴을 찾지 못해 건너뜀")
            continue
        dst = out / f"{f.stem}_protected.png"
        result.save(dst)
        print(f"[{f.name}] 얼굴 {len(faces)}개 → {dst}")
        for i, r in enumerate(faces, 1):
            print(f"   얼굴 {i}: 원본과의 유사도 {r.similarity_after:.2f} ({verdict(r.similarity_after)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

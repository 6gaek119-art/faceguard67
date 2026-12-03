"""FaceGuard 핵심 엔진.

사진 속 얼굴 영역에 사람 눈에는 거의 보이지 않는 미세한 노이즈(적대적 섭동)를 넣어,
얼굴 인식/임베딩 모델이 "다른 사람"으로 인식하도록 만든다.
딥페이크·얼굴 합성 도구 대부분이 이런 얼굴 임베딩 모델에 의존하므로
무단 학습과 합성의 품질을 떨어뜨리는 것이 목표다 (Fawkes 계열 방식).

원리: 원본 얼굴 임베딩과의 코사인 유사도를 '최소화'하는 방향으로
L-무한대 노름 eps 이내에서 PGD(Projected Gradient Descent)를 수행한다.
변환에 강해지도록 매 스텝 얼굴 박스 흔들기 + 해상도 저하를 섞는다(EOT).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from facenet_pytorch import MTCNN, InceptionResnetV1

Box = Tuple[int, int, int, int]

# eps: 픽셀당 최대 변화량(0~1 스케일), steps: 최적화 반복 횟수
PRESETS = {
    "low": dict(eps=4 / 255, steps=60),
    "medium": dict(eps=8 / 255, steps=100),
    "high": dict(eps=12 / 255, steps=150),
}

FACE_SIZE = 160  # InceptionResnetV1 입력 크기


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class FaceResult:
    box: Box
    similarity_after: float  # 원본 얼굴과의 코사인 유사도 (1.0 = 동일, 낮을수록 보호 강함)


class Protector:
    def __init__(self, device: Optional[torch.device] = None, seed: int = 0):
        self.device = device or pick_device()
        # 검출은 한 번만 하므로 호환성이 좋은 CPU에서 실행
        self.detector = MTCNN(keep_all=True, device="cpu")
        # 서로 다른 데이터로 학습된 두 모델을 함께 속여 다른 모델로의 전이성을 높인다
        self.encoders: List[torch.nn.Module] = []
        for weights in ("vggface2", "casia-webface"):
            m = InceptionResnetV1(pretrained=weights).eval().to(self.device)
            for p in m.parameters():
                p.requires_grad_(False)
            self.encoders.append(m)
        self.rng = random.Random(seed)

    # ---------- 검출 ----------
    def detect(self, img: Image.Image, min_prob: float = 0.9) -> List[Box]:
        boxes, probs = self.detector.detect(img)
        if boxes is None:
            return []
        W, H = img.size
        out: List[Box] = []
        for b, p in zip(boxes, probs):
            if p is None or p < min_prob:
                continue
            x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
            x2, y2 = min(W, int(round(b[2]))), min(H, int(round(b[3])))
            if x2 - x1 >= 20 and y2 - y1 >= 20:
                out.append((x1, y1, x2, y2))
        return out

    # ---------- 미분 가능한 전처리 ----------
    def _crop(self, x: torch.Tensor, box: Box, jitter: float = 0.0) -> torch.Tensor:
        _, _, H, W = x.shape
        x1, y1, x2, y2 = box
        if jitter:
            w, h = x2 - x1, y2 - y1
            s = 1 + self.rng.uniform(-jitter, jitter)
            cx = (x1 + x2) / 2 + self.rng.uniform(-jitter, jitter) * w
            cy = (y1 + y2) / 2 + self.rng.uniform(-jitter, jitter) * h
            w, h = w * s, h * s
            x1, x2 = int(max(0, cx - w / 2)), int(min(W, cx + w / 2))
            y1, y2 = int(max(0, cy - h / 2)), int(min(H, cy + h / 2))
        c = x[:, :, y1:y2, x1:x2]
        return F.interpolate(c, size=(FACE_SIZE, FACE_SIZE), mode="bilinear", align_corners=False)

    def _augment(self, c: torch.Tensor) -> torch.Tensor:
        # 업로드 시 리사이즈·압축으로 해상도가 떨어지는 상황을 흉내
        s = self.rng.uniform(0.6, 1.0)
        if s < 0.98:
            n = max(32, int(FACE_SIZE * s))
            c = F.interpolate(c, size=(n, n), mode="bilinear", align_corners=False)
            c = F.interpolate(c, size=(FACE_SIZE, FACE_SIZE), mode="bilinear", align_corners=False)
        return c

    @staticmethod
    def _embed(enc: torch.nn.Module, c: torch.Tensor) -> torch.Tensor:
        # facenet-pytorch 의 fixed_image_standardization 과 동일
        return F.normalize(enc((c * 255 - 127.5) / 128.0), dim=1)

    # ---------- 보호 ----------
    def protect(
        self,
        img: Image.Image,
        strength: str = "medium",
        max_side: int = 2048,
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[Image.Image, List[FaceResult]]:
        """얼굴에 보호 노이즈를 넣은 이미지와 얼굴별 결과를 돌려준다.
        얼굴이 없으면 (원본, []) 을 돌려준다. 결과는 반드시 PNG 로 저장할 것."""
        cfg = PRESETS[strength]
        img = ImageOps.exif_transpose(img).convert("RGB")  # 회전 보정 + 메타데이터 제거
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.LANCZOS)

        boxes = self.detect(img)
        if not boxes:
            return img, []

        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
        x = x.permute(2, 0, 1).unsqueeze(0).to(self.device)

        # 얼굴 주변(30% 여유)만 수정하고 배경은 그대로 둔다
        _, _, H, W = x.shape
        mask = torch.zeros_like(x[:, :1])
        for x1, y1, x2, y2 in boxes:
            mx, my = int((x2 - x1) * 0.3), int((y2 - y1) * 0.3)
            mask[..., max(0, y1 - my):min(H, y2 + my), max(0, x1 - mx):min(W, x2 + mx)] = 1

        with torch.no_grad():
            targets = [[self._embed(e, self._crop(x, b)) for b in boxes] for e in self.encoders]

        eps, steps = cfg["eps"], cfg["steps"]
        alpha = max(eps / 10, 2.5 * eps / steps)
        delta = torch.zeros_like(x, requires_grad=True)

        for i in range(steps):
            xa = (x + delta * mask).clamp(0, 1)
            loss = x.new_zeros(())
            for enc, tgts in zip(self.encoders, targets):
                for b, t in zip(boxes, tgts):
                    c = self._augment(self._crop(xa, b, jitter=0.1))
                    loss = loss + F.cosine_similarity(self._embed(enc, c), t).sum()
            loss.backward()
            with torch.no_grad():
                delta -= alpha * delta.grad.sign()  # 유사도를 낮추는 방향
                delta.clamp_(-eps, eps)
            delta.grad.zero_()
            if progress:
                progress(i + 1, steps)

        with torch.no_grad():
            xa = torch.round((x + delta * mask).clamp(0, 1) * 255) / 255  # 8비트 저장 상태로 평가
            results = []
            for j, b in enumerate(boxes):
                sims = [
                    F.cosine_similarity(self._embed(e, self._crop(xa, b)), targets[k][j]).item()
                    for k, e in enumerate(self.encoders)
                ]
                results.append(FaceResult(box=b, similarity_after=float(np.mean(sims))))
            arr = (xa[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)

        return Image.fromarray(arr), results

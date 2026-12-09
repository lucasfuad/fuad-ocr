"""Detector de linhas PP-OCRv6 na CPU.

O PaddleOCR vem do grupo opcional `worker` e só é importado dentro de
`criar_detector`: o gateway e a suíte comum nunca o carregam. A imagem é decodificada
em memória e o detector roda uma chamada por vez no processo, numa thread do
adaptador. Sem o pacote, o adaptador sobe com o detector desligado e as linhas saem
sem caixa; o registro guarda só esse fato, nunca a imagem nem a mensagem do erro.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from fuad_ocr.alinhamento import DISPOSITIVO_DO_DETECTOR
from fuad_ocr.worker.configuracao import ConfigWorker

registro = logging.getLogger("fuad_ocr.worker.detector")

Detectar = Callable[[bytes], list[Any]]


def criar_detector(config: ConfigWorker) -> Detectar | None:
    if not config.detector.ligado:
        return None
    try:
        import cv2  # noqa: PLC0415 — grupo opcional `worker`
        import numpy as np  # noqa: PLC0415
        from paddleocr import TextDetection  # noqa: PLC0415
    except ImportError:
        registro.warning("detector_indisponivel motivo=pacote_ausente")
        return None

    # Sem oneDNN: no paddlepaddle 3.3 o PP-OCRv6 det na CPU falha em toda página com
    # `NotImplementedError` (ConvertPirAttribute2RuntimeAttribute) quando o oneDNN está ligado;
    # sem ele, ~0,4 s por página na CPU do notebook.
    modelo = TextDetection(
        model_name=config.detector_modelo,
        model_dir=str(config.detector_dir),
        device=DISPOSITIVO_DO_DETECTOR,
        enable_mkldnn=False,
    )
    trava = threading.Lock()

    def detectar(dados: bytes) -> list[Any]:
        imagem = cv2.imdecode(np.frombuffer(dados, dtype=np.uint8), cv2.IMREAD_COLOR)
        if imagem is None:
            raise ValueError("imagem_invalida")
        with trava:
            resultados = modelo.predict(imagem, batch_size=1)
        poligonos: list[Any] = []
        for resultado in resultados:
            poligonos.extend(np.asarray(resultado["dt_polys"]).tolist())
        return poligonos

    return detectar

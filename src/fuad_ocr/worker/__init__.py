"""Worker do fuad-ocr: adaptador do vLLM com o LightOnOCR-2-1B no host da GPU.

Só o worker importa este pacote; o gateway nunca o importa, e a imagem do gateway não
leva as dependências do grupo opcional `worker` (PaddleOCR).
"""

"""
Extrai características das imagens com o DINOv2 large e salva um CSV pra cada conjunto:

    caracteristicas/train/dinov2.csv
    caracteristicas/test/dinov2.csv
    caracteristicas/val/dinov2.csv

Cada CSV tem a forma: image_path, label, f0, f1, ..., f1023
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel
from dotenv import load_dotenv
from torch.utils.data import Dataset, DataLoader


load_dotenv()


ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "datasets"
OUTPUT_DIR = ROOT / "caracteristicas"

DATASETS = ["train", "test", "val"]
FILE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

MODEL = "facebook/dinov2-large"
# vai ser o nome do arquivo final gerado
EXTRACTOR_SHORT_NAME = "dinov2"
BATCH_SIZE = 32

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

def list_images(set_dir):
    """Retorna lista de (caminho, label), com a label vindo do nome da subpasta."""
    itens = []
    for class_dir in sorted(dir for dir in set_dir.iterdir() if dir.is_dir()):
        for file in sorted(class_dir.iterdir()):
            if file.suffix.lower() in FILE_EXTENSIONS:
                itens.append((file, class_dir.name))
    return itens


def extract_batch_to_process(paths, processor, model):
    """Passa um lote de imagens pelo modelo e devolve uma matriz (n_imagens x n_features)."""
    images = [Image.open(c).convert("RGB") for c in paths]
    inputs = processor(images=images, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    # pooler_output = token CLS, isto é, o vetor de características que representa a imagem toda
    return outputs.pooler_output.cpu().numpy()


def process_dataset(dataset_name, processor, model):
    items = list_images(DATASETS_DIR / dataset_name)
    paths = [c for c, _ in items]
    labels = [r for _, r in items]

    loader = DataLoader(
        ImagesSet(paths, processor),
        batch_size=BATCH_SIZE,
        num_workers=4, # processos carregando imagens em paralelo
        shuffle=False, # a ordem precisa bater com as labels, então não podemos embaralhar
        pin_memory=(device == "cuda"),
    )

    blocks = []
    with torch.inference_mode():
        for pixel_values in tqdm(loader, desc=dataset_name):
            outputs = model(pixel_values=pixel_values.to(device))
            blocks.append(outputs.pooler_output.float().cpu().numpy())
    features = np.vstack(blocks)

    df = pd.DataFrame(features, columns=[f"f{i}" for i in range(features.shape[1])])
    # caminho relativo à raiz, para servir de chave ao juntar extratores dps
    df.insert(0, "label", labels)
    df.insert(0, "image_path", [str(c.relative_to(ROOT)) for c in paths])

    pasta = OUTPUT_DIR / dataset_name
    pasta.mkdir(parents=True, exist_ok=True)
    arquivo = pasta / f"{EXTRACTOR_SHORT_NAME}.csv"
    df.to_csv(arquivo, index=False, float_format="%.5f")
    print(f"{dataset_name}: {features.shape[0]} imagens x {features.shape[1]} features -> {arquivo}")


class ImagesSet(Dataset):
    """Abre e pré-processa uma imagem, rodando dentro de workers em paralelo."""

    def __init__(self, caminhos, processor):
        self.caminhos = caminhos
        self.processor = processor

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, i):
        imagem = Image.open(self.caminhos[i]).convert("RGB")
        return self.processor(images=imagem, return_tensors="pt")["pixel_values"][0]


def main():
    print(f"Carregando {MODEL} em {device}...")
    processor = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()

    for conjunto in DATASETS:
        process_dataset(conjunto, processor, model)


if __name__ == "__main__":
    main()

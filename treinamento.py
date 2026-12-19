
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
from rede_neural import MinhaIA

transformacao = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

treino = datasets.ImageFolder(
    "dataset/treino",
    transform=transformacao
)

validacao = datasets.ImageFolder(
    "dataset/validacao",
    transform=transformacao
)

dados_treino = DataLoader(
    treino, batch_size=32, shuffle=True
)

dados_validacao = DataLoader(
    validacao, batch_size=32
)

modelo = MinhaIA()

criterio = nn.CrossEntropyLoss()

otimizador = torch.optim.Adam(
    modelo.parameters(), lr=0.001
)

epocas = 20

for epoca in range(epocas):

    modelo.train()
    perda_total = 0

    for imagens, respostas in dados_treino:

        otimizador.zero_grad()

        previsoes = modelo(imagens)

        perda = criterio(previsoes, respostas)

        perda.backward()
        otimizador.step()

        perda_total += perda.item()

    modelo.eval()

    acertos = 0
    total = 0

    with torch.no_grad():

        for imagens, respostas in dados_validacao:

            previsoes = modelo(imagens)
            classes = previsoes.argmax(dim=1)

            acertos += (classes == respostas).sum().item()
            total += respostas.size(0)

    precisao = 100 * acertos / total

    print(
        f"Epoca {epoca + 1}/{epocas} | "
        f"Erro: {perda_total / len(dados_treino):.4f} | "
        f"Precisao: {precisao:.2f}%"
    )

Path("modelos").mkdir(exist_ok=True)

torch.save({
    "pesos": modelo.state_dict(),
    "classes": treino.classes
}, "modelos/ia.pth")

print("Treinamento concluido!")

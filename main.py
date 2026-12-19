
import torch
from rede_neural import MinhaIA

modelo = MinhaIA()

imagem = torch.rand(1, 3, 64, 64)

resultado = modelo(imagem)

probabilidades = torch.softmax(resultado, dim=1)

print(modelo)

print("Correto:", probabilidades[0][0].item() * 100)
print("Errado:", probabilidades[0][1].item() * 100)

print("Total de parametros:", sum(
    p.numel() for p in modelo.parameters()
))
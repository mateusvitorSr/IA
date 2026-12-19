"""Dina - observacao visual usando o modelo MinhaIA ja treinado.
Nao movimenta o mouse, nao clica e nao altera o modelo.
"""
import argparse
import time
from pathlib import Path

import cv2
import mss
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from rede_neural import MinhaIA

BASE = Path(__file__).resolve().parent
JANELA = "Dina - visao ao vivo"

TRANSFORMACAO = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])


def carregar_modelo(dispositivo):
    caminho = BASE / "modelos" / "ia.pth"
    if not caminho.is_file():
        raise FileNotFoundError("Execute treinamento.py primeiro: modelos/ia.pth nao existe.")
    checkpoint = torch.load(caminho, map_location=dispositivo, weights_only=True)
    classes = checkpoint["classes"]
    if "corretos" not in classes or "errados" not in classes:
        raise ValueError("O modelo precisa das classes corretos e errados.")
    modelo = MinhaIA().to(dispositivo)
    modelo.load_state_dict(checkpoint["pesos"])
    modelo.eval()
    return modelo, classes.index("corretos")


def ler_alvo():
    caminho = BASE / "alvo.png"
    if not caminho.is_file():
        raise FileNotFoundError("Coloque alvo.png na pasta do projeto.")
    with Image.open(caminho) as imagem:
        alvo = np.array(imagem.convert("L"))
    if min(alvo.shape) < 8 or alvo.std() < 2:
        raise ValueError("Recorte um alvo com detalhes visuais e tamanho de pelo menos 8 pixels.")
    return alvo


def capturar(sct, regiao):
    return cv2.cvtColor(np.asarray(sct.grab(regiao)), cv2.COLOR_BGRA2BGR)


def selecionar_regiao(sct, monitor):
    tela = capturar(sct, monitor)
    h, w = tela.shape[:2]
    fator = min(1.0, 1100 / w, 720 / h)
    mini = cv2.resize(tela, (max(1, round(w*fator)), max(1, round(h*fator))))
    nome = "Selecione a area a observar - ENTER confirma, ESC cancela"
    print("Arraste um retangulo sobre a pagina que deseja observar. ENTER confirma.")
    x, y, a, b = cv2.selectROI(nome, mini, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    if not a or not b:
        return None
    sx, sy = w / mini.shape[1], h / mini.shape[0]
    x0, y0 = round(x*sx), round(y*sy)
    x1, y1 = min(w, round((x+a)*sx)), min(h, round((y+b)*sy))
    return dict(left=monitor["left"]+x0, top=monitor["top"]+y0,
                width=x1-x0, height=y1-y0)


def iou(a, b):
    x, y, w, h = a
    X, Y, W, H = b
    inter = max(0, min(x+w, X+W)-max(x, X)) * max(0, min(y+h, Y+H)-max(y, Y))
    return inter / max(1, w*h + W*H - inter)


def buscar_candidatos(frame, alvo, limiar):
    H, W = frame.shape[:2]
    fator = min(1.0, 1100 / W)
    cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mini = cv2.resize(cinza, (max(1, round(W*fator)), max(1, round(H*fator))))
    sx, sy = W/mini.shape[1], H/mini.shape[0]
    ah, aw = alvo.shape
    escalas = sorted(set(np.geomspace(0.30, 2.5, 15).tolist() + [1.0]))
    candidatos = []
    for escala in escalas:
        w, h = round(aw*escala/sx), round(ah*escala/sy)
        if min(w, h) < 8 or w > mini.shape[1] or h > mini.shape[0]:
            continue
        ref = cv2.resize(alvo, (w, h))
        if ref.std() < 2:
            continue
        mapa = cv2.matchTemplate(mini, ref, cv2.TM_CCOEFF_NORMED)
        for _ in range(10):
            _, nota, _, (x, y) = cv2.minMaxLoc(mapa)
            if nota < limiar:
                break
            mapa[max(0,y-h//2):y+h//2+1, max(0,x-w//2):x+w//2+1] = -1
            x0,y0 = round(x*sx),round(y*sy)
            x1,y1 = min(W,round((x+w)*sx)),min(H,round((y+h)*sy))
            candidatos.append((float(nota), (x0,y0,x1-x0,y1-y0)))
    candidatos.sort(reverse=True, key=lambda c: c[0])
    unicos = []
    for nota, caixa in candidatos:
        if not any(iou(caixa, c[1]) > .70 for c in unicos):
            unicos.append((nota, caixa))
        if len(unicos) >= 60:
            break
    return unicos


def classificar(frame, candidatos, modelo, indice, dispositivo):
    if not candidatos:
        return []
    entradas = []
    for _, (x,y,w,h) in candidatos:
        rgb = cv2.cvtColor(frame[y:y+h,x:x+w], cv2.COLOR_BGR2RGB)
        entradas.append(TRANSFORMACAO(Image.fromarray(rgb)))
    lote = torch.stack(entradas).to(dispositivo)
    with torch.inference_mode():
        notas = modelo(lote).softmax(dim=1)[:, indice].cpu().tolist()
    return [(float(nota), visual, caixa)
            for nota, (visual, caixa) in zip(notas, candidatos)]


def filtrar(resultados, limiar):
    aceitos = []
    for nota, visual, caixa in sorted(resultados, reverse=True, key=lambda c: c[0]):
        if nota < limiar:
            break
        if not any(iou(caixa, c[2]) > .35 for c in aceitos):
            aceitos.append((nota, visual, caixa))
    return aceitos


def texto(img, mensagem, x, y, cor, escala=.55):
    y = max(18, y)
    (w,h), base = cv2.getTextSize(mensagem, cv2.FONT_HERSHEY_SIMPLEX, escala, 1)
    cv2.rectangle(img, (x,max(0,y-h-5)), (x+w+8,y+base+3), (20,20,20), -1)
    cv2.putText(img, mensagem, (x+4,y), cv2.FONT_HERSHEY_SIMPLEX,
                escala, cor, 1, cv2.LINE_AA)


def mostrar(frame, resultados, aceitos, limiar, fps, pausado):
    img = frame.copy()
    for nota, visual, (x,y,w,h) in aceitos:
        cv2.rectangle(img, (x,y), (x+w-1,y+h-1), (60,230,80), 2)
        texto(img, f"IA {nota:.1%} | visual {visual:.1%}",
              x, y-6 if y > 25 else y+22, (60,230,80))
    melhor = max((r[0] for r in resultados), default=None)
    melhor_txt = "-" if melhor is None else f"{melhor:.1%}"
    texto(img, f"{'PAUSADO | ' if pausado else ''}Alvos: {len(aceitos)} | Candidatos: {len(resultados)}", 6, 22, (255,255,255))
    texto(img, f"Melhor IA: {melhor_txt} | Limiar: {limiar:.0%} | {fps:.1f} FPS", 6, 46, (255,255,255))
    h,w = img.shape[:2]
    f = min(1., 1050/w, 700/h)
    if f < 1:
        img = cv2.resize(img, (max(1,round(w*f)),max(1,round(h*f))))
    cv2.imshow(JANELA, img)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--monitor", type=int, default=1)
    p.add_argument("--confianca", type=float, default=.85)
    p.add_argument("--visual", type=float, default=.45)
    args = p.parse_args()
    if not 0 < args.confianca <= 1 or not 0 < args.visual <= 1:
        p.error("Os limiares devem estar entre 0 e 1.")
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo, indice = carregar_modelo(dispositivo)
    alvo = ler_alvo()
    print("Modelo carregado. Dispositivo:", dispositivo)
    print("Modo observacao: nenhum clique ou movimento automatico.")
    with mss.mss() as sct:
        if not 1 <= args.monitor < len(sct.monitors):
            p.error(f"Monitor invalido. Disponiveis: 1 a {len(sct.monitors)-1}.")
        regiao = selecionar_regiao(sct, sct.monitors[args.monitor])
        if regiao is None:
            print("Selecao cancelada.")
            return
        cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(JANELA, min(800,regiao["width"]), min(600,regiao["height"]))
        print("Mova a janela Dina para fora da area selecionada, evitando capturar a propria previa.")
        print("Na janela Dina: Q/ESC sai | ESPACO pausa | +/- ajusta confianca.")
        print("Comecando em 5 segundos...")
        # Exibe uma previa enquanto o usuario posiciona a janela.
        frame = capturar(sct, regiao)
        mostrar(frame, [], [], args.confianca, 0., True)
        cv2.waitKey(1)
        for _ in range(50):
            if cv2.waitKey(100) & 255 in (27, ord("q")):
                cv2.destroyAllWindows()
                return
        pausado = False
        limiar = args.confianca
        resultados = []
        fps = 0.
        ultimo_log = 0.
        try:
            while True:
                inicio = time.perf_counter()
                if not pausado:
                    frame = capturar(sct, regiao)
                    candidatos = buscar_candidatos(frame, alvo, args.visual)
                    resultados = classificar(frame, candidatos, modelo, indice, dispositivo)
                    fps = 1 / max(time.perf_counter() - inicio, .001)
                aceitos = filtrar(resultados, limiar)
                mostrar(frame, resultados, aceitos, limiar, fps, pausado)
                if not pausado and time.monotonic() - ultimo_log >= 2:
                    melhor = max((r[0] for r in resultados), default=None)
                    print(f"Candidatos: {len(resultados)} | Alvos: {len(aceitos)} | Melhor IA: " +
                          ("sem candidato" if melhor is None else f"{melhor:.1%}"), flush=True)
                    ultimo_log = time.monotonic()
                tecla = cv2.waitKey(40 if pausado else 1) & 255
                if tecla in (27, ord("q"), ord("Q")):
                    break
                if tecla == ord(" "):
                    pausado = not pausado
                elif tecla in (ord("+"), ord("=")):
                    limiar = min(.99, limiar+.05)
                elif tecla in (ord("-"), ord("_")):
                    limiar = max(.05, limiar-.05)
                if cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nEncerrado.")
    except (FileNotFoundError, ValueError) as erro:
        print("Erro:", erro)
        raise SystemExit(1)

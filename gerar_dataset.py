from pathlib import Path
import argparse
import random
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
import numpy as np

BASE = Path(__file__).resolve().parent
SIZE = 64

def fundo(rng):
    cor = tuple(rng.randint(15, 235) for _ in range(3))
    im = Image.new('RGB', (SIZE, SIZE), cor)
    d = ImageDraw.Draw(im)
    for _ in range(rng.randint(0, 5)):
        x,y = rng.randrange(64),rng.randrange(64)
        d.rectangle((x,y,x+rng.randrange(3,25),y+rng.randrange(3,25)), fill=tuple(rng.randrange(256) for _ in range(3)))
    return im

def positivo(ref, rng):
    im = fundo(rng)
    obj = ref.copy()
    obj.thumbnail((n:=rng.randint(42,60), n), Image.Resampling.LANCZOS)
    obj = obj.rotate(rng.uniform(-20,20), resample=Image.Resampling.BICUBIC, expand=True)
    obj.thumbnail((62,62), Image.Resampling.LANCZOS)
    x = rng.randint(0,64-obj.width); y = rng.randint(0,64-obj.height)
    im.paste(obj,(x,y),obj)
    return im

def negativo(rng):
    im = fundo(rng); d = ImageDraw.Draw(im)
    x,y = rng.randint(5,16),rng.randint(5,16)
    w,h = rng.randint(28,45),rng.randint(28,45)
    cor = lambda: tuple(rng.randrange(256) for _ in range(3))
    tipo = rng.randrange(5)
    if tipo == 0: d.ellipse((x,y,x+w,y+h),fill=cor(),outline=cor(),width=3)
    elif tipo == 1: d.rectangle((x,y,x+w,y+h),fill=cor(),outline=cor(),width=3)
    elif tipo == 2: d.polygon([(x+w//2,y),(x,y+h),(x+w,y+h)],fill=cor())
    elif tipo == 3:
        d.ellipse((x,y,x+w,y+h),fill=cor(),outline=cor(),width=2)
        d.line((x+w//2,y+h//2,x+w//2,y+4),fill=cor(),width=3)
        d.line((x+w//2,y+h//2,x+w-5,y+h//2),fill=cor(),width=3)
    else:
        for _ in range(5):
            a,b=rng.randrange(45),rng.randrange(45)
            d.line((a,b,a+15,b+15),fill=cor(),width=3)
    return im

def variar(im,rng,np_rng):
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(.7,1.3))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(.8,1.2))
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0,.8)))
    arr = np.asarray(im,dtype=np.float32) + np_rng.normal(0,rng.uniform(0,7),(64,64,3))
    return Image.fromarray(np.clip(arr,0,255).astype('uint8'))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--alvo',type=Path,default=BASE/'alvo.png')
    p.add_argument('--treino',type=int,default=500)
    p.add_argument('--validacao',type=int,default=100)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if min(args.treino,args.validacao)<1: p.error('Quantidades devem ser positivas.')
    if not args.alvo.is_file(): p.error(f'Imagem nao encontrada: {args.alvo}')
    with Image.open(args.alvo) as src: ref=ImageOps.exif_transpose(src).convert('RGBA')
    for split,n,seed in [('treino',args.treino,args.seed),('validacao',args.validacao,args.seed+100000)]:
        rng=random.Random(seed); np_rng=np.random.default_rng(seed)
        for classe,gerar in [('corretos',lambda: positivo(ref,rng)),('errados',lambda: negativo(rng))]:
            pasta=BASE/'dataset'/split/classe; pasta.mkdir(parents=True,exist_ok=True)
            for i in range(n):
                variar(gerar(),rng,np_rng).save(pasta/f'sintetico_{seed}_{i:05d}.png')
            print(f'{split}/{classe}: {n} imagens geradas')
    print('Dataset sintetico pronto. Adicione capturas reais independentes para validar o modelo.')

if __name__=='__main__': main()

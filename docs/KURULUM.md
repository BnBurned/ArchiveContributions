# Kurulum

## Gereksinimler

- Python 3.11 veya üstü
- Ekran kartı gerekmez, model işlemcide çalışır

```bash
python3 -m venv env
env/bin/pip install -e ".[dev,embed]"
```

`embed` embedding kitaplıklarını, `dev` test ve kod denetimi araçlarını kurar.

## Model

vB2, `minishlab/potion-multilingual-128M` modelini kullanır. Model ilk açılışta Hugging Face'ten indirilir (yaklaşık 530 MB), sonra yerelden okunur. Açılırken dosya boyutundan çok daha fazla RAM kullanır; RAM'i az cihazlar için vB3.AIO'nun küçük ayarlarına bakın.

Öğrenilmiş sıralayıcı paketin içindedir (`archive/vb2_model.json`), ayrıca indirilmez.

## İnternetsiz kullanım

1. İnternetli bir bilgisayarda `python ornek_vb2.py` çalıştırın; model indirilir.
2. Hugging Face önbelleğini (`~/.cache/huggingface` veya `HF_HOME` ile verdiğiniz klasör) hedef bilgisayara kopyalayın.
3. Hedefte ağ erişimini kapatın:

```bash
export HF_HUB_OFFLINE=1
```

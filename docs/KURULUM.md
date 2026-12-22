# Kurulum

## Gereksinimler

- Python 3.11 veya üstü
- Ekran kartı gerekmez, modeller işlemcide çalışır

```bash
python3 -m venv env
env/bin/pip install -e ".[dev,embed]"
```

| Kurulum | İçerik |
|---|---|
| `pip install -e .` | Yalnız çekirdek; `hashing` embedder'ı ile çalışır |
| `pip install -e ".[embed]"` | potion, gemma ve reranker için gereken kitaplıklar |
| `pip install -e ".[dev,embed]"` | Ek olarak test ve kod denetimi araçları |

## Modeller

Hafıza açılırken hiçbir şey indirilmez. Modeli önce bir komutla indirirsiniz; eksikse hata mesajı gereken komutu yazar.

```bash
python -m archive.models list
```

```bash
python -m archive.models download potion
```

Bir hazır ayarın bütün modellerini birlikte indirmek için:

```bash
python -m archive.models download --preset small
```

İndirmeden önce boyut, kaynak ve lisans gösterilir, onay istenir. Her dosyanın sağlama kodu kontrol edilir; yarım veya bozuk dosya kullanılmaz.

| Ad | Ne için | Boyut | Dil | Lisans |
|---|---|---|---|---|
| `potion` | `embedder = "potion"` | 530 MB | Çok dilli | MIT |
| `gemma` | `embedder = "gemma"` | 1,2 GB | Çok dilli | Gemma koşulları |
| `potion-2m` | `micro` ayarı | 8 MB | İngilizce | MIT |
| `potion-8m` | `small` ayarı | 31 MB | İngilizce | MIT |
| `potion-32m` | `medium` ayarı | 131 MB | İngilizce | MIT |
| `tinybert-l2` | En küçük reranker | 5 MB | İngilizce | Apache-2.0 |
| `minilm` | Küçük reranker | 24 MB | İngilizce | Apache-2.0 |
| `bge-reranker-base` | Büyük reranker | 296 MB | Çok dilli | Depoda belirtilmemiş |

`nano` ayarı (`embedder = "hashing"`) hiçbir model dosyası istemez.

- Onayı betik içinde vermek için `--yes` ekleyin. Gemma için ayrıca `--accept-license` gerekir; önce [koşulları](https://ai.google.dev/gemma/terms) okuyun.
- Dosya boyutu RAM ihtiyacı değildir. Özellikle `potion` açılırken dosyasından çok daha fazla yer kaplar.

### Dosya desteği

Kitaplıklar:

```bash
pip install -e ".[files]"
```

Modeller yalnız kullanacağınız türler için gerekir. PDF, Word, TXT, MD ve müzik model istemez.

| Tür | Komut | Boyut | Lisans |
|---|---|---|---|
| Resimdeki yazı | `python -m archive.models download --files ocr` | 10 MB | Apache-2.0 |
| Ses | `python -m archive.models download --files audio` | 80 MB | Apache-2.0 |
| Fotoğraf | `python -m archive.models download --files photo` | 156 MB | MIT |

MP3, M4A ve video için bilgisayarda `ffmpeg` bulunmalıdır; macOS'ta hazır gelen `afconvert` de kullanılır.

### Diğer komutlar

| Komut | Ne yapar |
|---|---|
| `python -m archive.models status --verify` | Modellerin nerede olduğunu gösterir, dosyaları denetler |
| `python -m archive.models path potion` | Modelin klasörünü yazar |
| `python -m archive.models remove potion` | Modeli onay alarak siler |

### Model klasörü

Modeller `~/.cache/archive-models` içine iner. Değiştirmek için `ARCHIVE_MODELS_DIR` ortam değişkenini kullanın. Hugging Face önbelleğinde zaten bulunan modeller de kullanılır.

Reranker seviyeleri modellerini bu klasörde kendileri bulur: `tiny` → `tinybert-l2`, `light` → `minilm`, `heavy` → `bge-reranker-base`. İşlemciye uygun dosya kendiliğinden seçilir.

## İnternetsiz cihaz

1. İnternetli bir bilgisayarda modeli indirin. Hedef cihazın işlemcisi farklıysa reranker'lar için `--all-platforms` ekleyin.
2. Model klasörünü hedef cihaza kopyalayın.
3. Hedefte `ARCHIVE_MODELS_DIR` ile yerini gösterin ve denetleyin:

```bash
python -m archive.models status --verify
```

Python paketlerini de önceden hedef cihaza uygun olarak hazırlamanız gerekir.

## Kurulumu denemek

Model indirmeden:

```bash
python ornek.py
```

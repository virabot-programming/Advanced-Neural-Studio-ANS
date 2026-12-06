# Advanced Neural Studio

Advanced Neural Studio, PyTorch üzerinde eğitim yapabilen modüler bir Transformer dil modeli
projesidir. Bu depo; karakter, kelime ve Hugging Face tokenizers desteğiyle metin hazırlama,
RoPE konum kodlaması, flash/scaled-dot-product dikkat mekanizması, karışımlı hassasiyet,
gradient accumulation, dağıtık eğitim, checkpointing, metrik izleme ve üretim biçiminde metin
üretimi sağlar.

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## Tokenizer eğitme

```bash
ans-tokenizer --input data/corpus.txt --output artifacts/tokenizer.json --vocab-size 8000
```

## Eğitim

```bash
ans-train --config configs/small.yaml
```

## Metin üretimi

```bash
ans-generate --checkpoint artifacts/checkpoints/best.pt --prompt "Geçmiş ve gelecek"
```

## Proje yapısı

- `src/advanced_ai/model/`: Transformer mimarisi, dikkat ve kayıp fonksiyonları
- `src/advanced_ai/data/`: metin hazırlama ve veri setleri
- `src/advanced_ai/training/`: eğitim döngüsü, scheduler ve checkpoint yönetimi
- `src/advanced_ai/cli/`: komut satırı araçları
- `src/advanced_ai/evaluation/`: metrikler
- `configs/`: eğitim profilleri

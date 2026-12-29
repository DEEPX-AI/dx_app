# sample/clip_rn50 -- CLIP RN50 text assets

The CPU half of OpenAI CLIP RN50's text tower, for the
`clip-text_resnet50_77x512_openai` examples. The `.dxnn` is the text transformer only;
the tokenizer, the token and position embedding, `ln_final` and `text_projection` run on
the CPU (`clip_text_encoder.hpp` / `clip_text_encoder.py`) and read these two files.

| Path | Content | sha256 |
| --- | --- | --- |
| `clip_rn50_text.nxclip` | `"NXCLIPT1"`, vocab 49408, context 77, width 512, embed 1024, then `token_embedding`, `positional_embedding`, `ln_final.weight`, `ln_final.bias`, `text_projection` (float32, 103,446,552 bytes) | `383a3b7ee6c1ccb4d742cffd9b577aed2151c0742374c2646e57a64a53995539` |
| `clip_bpe_merges.txt` | The BPE merges in rank order (262,145 lines) | `00355d3dacdab50cc354e8b8d50319795bd18404e817deec59e83c0ade4b234a` |
| `CLIP_LICENSE.md` | The licence of OpenAI CLIP | |

The examples (C++ and Python) read this folder by default. They look for the files in
`--text-assets`, else the config key `text_assets`, else this folder, else the directory
holding the `.dxnn`:

```bash
bin/clip-text_resnet50_77x512_openai_sync -m assets/models/clip-text_resnet50_77x512_openai.dxnn \
    --text "a photo of a dog"
```

## How the files were made

```bash
python3 scripts/export_clip_text_assets.py            # --out defaults to sample/clip_rn50
```

The script reads OpenAI's own files and checks the sha256 OpenAI publishes before using
them:

| Input | sha256 |
| --- | --- |
| `RN50.pt` (TorchScript checkpoint, `https://openaipublic.azureedge.net/clip/models/afeb0e10.../RN50.pt`) | `afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762` |
| `bpe_simple_vocab_16e6.txt.gz` (`https://github.com/openai/CLIP/raw/main/clip/bpe_simple_vocab_16e6.txt.gz`) | `924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a` |

## Licence

Both files are derived from OpenAI CLIP (`github.com/openai/CLIP`), MIT License,
Copyright (c) 2021 OpenAI. A copy is in [CLIP_LICENSE.md](CLIP_LICENSE.md).

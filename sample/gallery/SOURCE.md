# Precomputed demo galleries

The `.bin` files are image embedding databases. The table lists the input
folders recorded in the files. The filename identifies the encoder variant.
See the [gallery builder](../../scripts/build_gallery_database.py) for the format
and generation workflow.

| File | Inputs recorded in the file |
| --- | --- |
| `reid_repvgg-a0-reid_256x128.bin` | [ReID gallery crops](../reid/SOURCE.md) |
| `retrieval_clip-img_resnet50_224x224_openai.bin` | [ILSVRC2012 images](../ILSVRC2012/SOURCE.md) and [demo images](../img/SOURCE.md) |
| `vpr_eigenplaces-resnet18_512x512.bin` | [VPR database images](../vpr/SOURCE.md) |
| `vpr_eigenplaces-resnet50_512x512.bin` | [VPR database images](../vpr/SOURCE.md) |
| `vpr_pp-shituv2-feature-extraction_224x224.bin` | [VPR database images](../vpr/SOURCE.md) |

# Sample images

Sources and licenses of the images in this directory. The file names are DX-APP names; the
original name of every third-party file is listed below.

## COCO 2017 photographs

Files as distributed in the [COCO 2017 dataset](https://cocodataset.org), renamed and
otherwise unchanged. Each photograph is licensed by its author under
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). See also the
[COCO terms of use](https://cocodataset.org/#termsofuse).

| File | COCO file | Title | Author | Source |
| --- | --- | --- | --- | --- |
| `sample_kitchen.jpg` | val2017 `000000397133.jpg` | Kitchen | Maggie Stephens | [Flickr](https://www.flickr.com/photos/maggiew/6255196340/) |
| `sample_dark_room.jpg` | train2017 `000000022360.jpg` | Untitled | The Integer Club | [Flickr](https://www.flickr.com/photos/integer_club/8615700341/) |
| `sample_lowlight.jpg` | train2017 `000000412551.jpg` | Untitled | David Mican | [Flickr](https://www.flickr.com/photos/davidmican/41875162/) |
| `sample_suitcase.jpg` | train2017 `000000513505.jpg` | outdated | Taz (Flickr: sporkist) | [Flickr](https://www.flickr.com/photos/sporkist/143198576/) |

## Zenseact Open Dataset

`sample_road.jpg` is the front camera image of frame 065838 of the
[Zenseact Open Dataset (ZOD) Frames](https://zod.zenseact.com/frames/).
Copyright (C) 2022 Zenseact AB. License:
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the
[official ZOD licensing information](https://zod.zenseact.com/license/).

Changes: fisheye projection rectified, resized, cropped to 1080x540 and encoded as JPEG.
The `result.webp` images of the examples that show this image are adaptations of it under
the same license.

Required Zenseact notice:

> For this dataset, Zenseact AB has taken all reasonable measures to remove all personally identifiable information, including faces and license plates. To the extent that you like to request removal of specific images from the dataset, please contact privacy@zenseact.com.

## Darknet demo images

| File | Original file | Source |
| --- | --- | --- |
| `sample_street.jpg` | `data/dog.jpg` | [pjreddie/darknet](https://github.com/pjreddie/darknet) |
| `sample_horse.jpg` | `data/horses.jpg` | [pjreddie/darknet](https://github.com/pjreddie/darknet) |

## Other third-party images

| File | Source |
| --- | --- |
| `sample_dog.jpg` | Resized "Taka Shiba.jpg", released into the public domain by its author. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Taka_Shiba.jpg) |
| `sample_hand.jpg` | Third-party image (source: clipart-library.com). |

## Generated demo images

No third-party dataset source: `sample_lowres165x90.png`, `sample_lowres275x150.png`,
`sample_face.jpg`, `sample_face_a1.jpg`, `sample_face_a2.jpg`, `sample_face_b.jpg`,
`face_pair/*`, `sample_person_a1.jpg`, `sample_person_a2.jpg`, `sample_person_b.jpg`,
`person_pair/*`, `sample_crowd.jpg`, `sample_people.jpg`,
`sample_airport_satellite_view.png`, `sample_driver_monitoring.png`,
`sample_denoising.jpg` (grayscale crop of `sample_face.jpg` with Gaussian noise added).

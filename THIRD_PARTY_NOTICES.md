# Third-Party Notices

Last reviewed: 2026-12-28.

This repository's own source code and documentation are licensed under the MIT
License; see `LICENSE`. That license does **not** relicense third-party
libraries, model weights, system packages, or container base images.

No third-party source code or model weights are included in this repository.
Python dependencies are installed from PyPI when the Docker image is built.
Model weights are downloaded at first run from the official model repositories
named below into the local `models/` directory. Users are responsible for
complying with the license attached to the exact artifacts they download or
redistribute.

## Direct dependencies and runtime components

| Component | How this project uses it | License found in official project/model metadata | Official source |
|---|---|---|---|
| qwen-asr 0.0.6 | Python inference package for Qwen3-ForcedAligner; installed from PyPI at image build time | Apache License 2.0 | https://github.com/QwenLM/Qwen3-ASR |
| Qwen/Qwen3-ForcedAligner-0.6B weights | Forced-alignment model; downloaded at first run from Hugging Face or ModelScope, not bundled | Apache License 2.0 | https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B |
| faster-whisper 1.2.1 | Boundary location and omission checking; installed from PyPI at image build time | MIT License | https://github.com/SYSTRAN/faster-whisper |
| Systran/faster-whisper-small weights | CTranslate2 conversion of Whisper small; downloaded at first run, not bundled | MIT License on the Systran model card; OpenAI's Whisper repository also states MIT for its code and weights | https://huggingface.co/Systran/faster-whisper-small and https://github.com/openai/whisper |
| jieba 0.42.1 | Chinese word segmentation; installed from PyPI. This repository contains only a short list of ordinary example terms passed to `jieba.add_word`, not jieba's dictionary | MIT License | https://github.com/fxsjy/jieba |
| zhconv 1.4.3 | Traditional-to-Simplified conversion for the alignment layer; installed from PyPI | **GPL-2.0-or-later according to the official PyPI package metadata/classifiers. See the warning below.** | https://pypi.org/project/zhconv/ and https://github.com/gumblex/zhconv |
| modelscope 1.40.3 | Optional downloader for Qwen weights from ModelScope | Apache License 2.0 | https://github.com/modelscope/modelscope |
| PyTorch / torch 2.8.0 | Tensor runtime supplied by the Docker base image; not vendored in this repository | BSD-style license for PyTorch, with additional licenses for bundled components in the distributed build | https://github.com/pytorch/pytorch |
| torchaudio | May be present in the PyTorch base image or dependency environment; this project's own code does not import it directly | BSD-2-Clause | https://github.com/pytorch/audio |
| NumPy | Array conversion in the faster-whisper path; supplied through the runtime dependency environment | BSD-3-Clause for NumPy itself; binary wheels may bundle separately licensed libraries | https://numpy.org/devdocs/license.html |
| FFmpeg | External command-line program invoked as a subprocess for audio decoding and silence detection; installed from the base image's Debian/Ubuntu package repositories during image build | FFmpeg upstream is mainly LGPL-2.1-or-later, with optional GPL parts. Debian's default FFmpeg binaries use GPL-licensed files and are described by Debian as GPL-2.0-or-later, with some library flavors effectively GPL-3.0-or-later. Treat the installed binary according to its package copyright file. | https://ffmpeg.org/legal.html and the installed package's `/usr/share/doc/ffmpeg/copyright` |
| pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime | Docker base image referenced by `Dockerfile`; the image itself is not included in this repository | Composite image: Ubuntu/Debian packages, Python, PyTorch, NVIDIA CUDA/cuDNN components, and other packages each retain their own licenses and terms. It is not covered by this repository's MIT license. | https://hub.docker.com/r/pytorch/pytorch |

## Important distribution warning: zhconv and FFmpeg

`zhconv` is the main copyleft item in the Python dependency set. Its official
PyPI metadata for the pinned 1.4.3 release identifies the package as
GPL-2.0-or-later. This repository does not copy zhconv source code or its
conversion tables, and merely publishing this repository's own MIT-licensed
source with a `requirements.txt` reference is different from distributing a
prebuilt Docker image. However, the provided `Dockerfile` installs zhconv into
the image. Anyone who redistributes that built image, a bundled executable, or
another combined artifact must assess and satisfy the GPL obligations for the
included zhconv package, including corresponding-source and license-notice
requirements where applicable.

The same distinction applies to FFmpeg: this repository only calls an external
`ffmpeg` executable, but the Dockerfile installs Debian/Ubuntu's FFmpeg package
into the built image. Redistributing the built image therefore also requires
complying with the license terms of the exact FFmpeg binary and its libraries.

For the avoidance of doubt:

- Commercial use is not prohibited by the licenses listed above, but GPL/LGPL
  components impose copyleft and notice/source obligations on redistribution.
- Do not describe a prebuilt Docker image containing zhconv and FFmpeg as
  simply "MIT licensed" without qualification.
- If a permissive-only binary/image distribution is required, replace zhconv
  with a permissively licensed converter and review the FFmpeg build and base
  image separately before redistribution.
- This file covers direct components only. A redistributed Docker image also
  contains many transitive Python and operating-system packages; generate an
  SBOM/license inventory from the exact built image before publishing it.

## Model weights

Model weights are intentionally excluded from Git and from the Docker image.
At first run they are downloaded from the official repositories listed above
into the user's local `models/` volume. The Apache-2.0 and MIT terms of those
weights continue to apply to any copy the user keeps or redistributes. Do not
commit downloaded weights, user audio, manuscripts, or generated subtitles to
this repository; `.gitignore` and `.dockerignore` are configured to exclude
the contents of `models/`, `input/`, and `output/` except for `.gitkeep`
placeholder files.

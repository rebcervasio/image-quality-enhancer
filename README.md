# Image Quality Enhancer

> An open-source image denoising and enhancement end-to-end service powered by [MambaIRv2](https://github.com/csguoh/MambaIR) (CVPR 2025) — a state-of-the-art image restoration model based on the Mamba State Space architecture.

---

## Usage

Upload a low-quality image and output a clean, enhanced version. The service handles:

- **Denoising** — removes Gaussian noise, sensor noise, and compression artifacts
- **Deblurring** — recovers sharpness from motion or focus blur
- **General enhancement** — improves perceptual quality across a wide range of degradation types

No GPU required for inference. Designed to run efficiently on CPU.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                     Client                          │
│           (Web UI / API consumer)                   │
└──────────────────────┬──────────────────────────────┘
                       │ HTTP (multipart image upload)
┌──────────────────────▼──────────────────────────────┐
│                  FastAPI Service                    │
│              /enhance  /health                      │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│              Inference Core (Python)                │
│   preprocess → MambaIRv2 model → postprocess        │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│            MambaIRv2 (vendored weights)             │
│         PyTorch model / ONNX runtime                │
└─────────────────────────────────────────────────────┘
```

---

## Quickstart

### Prerequisites

- Python 3.10+
- Docker & Docker Compose (recommended)

### Run with Docker

```bash
git clone https://github.com/your-username/image-quality-enhancer.git
cd image-quality-enhancer

# Download model weights
python scripts/download_weights.py

# Start the service
docker-compose up --build
```

The API will be available at `http://localhost:8000` and the UI at `http://localhost:3000`.

### Run locally (without Docker)

```bash
pip install -r requirements.txt
python scripts/download_weights.py
uvicorn app.main:app --reload
```

---

## 📡 API Reference

### `POST /enhance`

Enhances a single image.

**Request**

```
Content-Type: multipart/form-data

image: <file>        # JPEG, PNG, or WebP. Max XMB TBD.
task:  <string>      # Optional. One of: "denoise", "deblur", "general" (default: "general")
```

**Response**

```
Content-Type: image/png

<enhanced image binary>
```

**Example with curl**

```bash
curl -X POST http://localhost:8000/enhance \
  -F "image=@my_photo.jpg" \
  -F "task=denoise" \
  --output enhanced.png
```

**Example with Python**

```python
import requests

with open("my_photo.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/enhance",
        files={"image": f},
        data={"task": "denoise"}
    )

with open("enhanced.png", "wb") as out:
    out.write(response.content)
```

### `GET /health`

Returns service status and model info.

```json
{
  "status": "ok",
  "model": "MambaIRv2",
  "backend": "onnx",
  "device": "cpu"
}
```

---

## 📁 Project Structure

```
image-quality-enhancer/
├── app/
│   ├── main.py            # FastAPI app and route definitions
│   ├── enhance.py         # Core enhance(image) -> image function
│   ├── preprocess.py      # Input normalization and resizing
│   └── postprocess.py     # Output formatting
│
├── model/
│   ├── architecture.py    # Vendored MambaIRv2 model definition
│   ├── weights/           # Downloaded pretrained weights (gitignored)
│   └── export_onnx.py     # Script to export PyTorch model to ONNX
│
├── frontend/
│   ├── index.html         # Drag-and-drop UI
│   └── app.js             # Before/after image comparison
│
├── scripts/
│   └── download_weights.py  # Downloads pretrained weights from HuggingFace
│
├── tests/
│   ├── test_enhance.py    # Unit tests for inference core
│   └── test_api.py        # Integration tests for API endpoints
│
├── .github/
│   └── workflows/
│       └── ci.yml         # Lint + test on push
│
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── NOTICES                # Attribution for MambaIR authors
├── LICENSE                # Apache 2.0
└── README.md
```

---

## ⚙️ Configuration

Environment variables (can be set in `.env` or docker-compose):

| Variable | Default | Description |
|---|---|---|
| `MODEL_BACKEND` | `onnx` | `onnx` for CPU, `pytorch` for GPU |
| `MODEL_TASK` | `general` | Default restoration task |
| `MAX_IMAGE_SIZE_MB` | `10` | Upload size limit |
| `MAX_IMAGE_DIMENSION` | `2048` | Longest edge limit before auto-resize |
| `LOG_LEVEL` | `info` | Logging verbosity |

---

## 🧠 Model Details

This service is built on **MambaIRv2** ([paper](https://arxiv.org/abs/2402.15648), [repo](https://github.com/csguoh/MambaIR)), published at CVPR 2025.

MambaIRv2 introduces a non-causal attentive State Space Model (SSM) backbone for image restoration. Compared to transformer-based approaches, it achieves competitive quality with significantly lower computational cost — making it well-suited for CPU inference.

**Vendored version:** commit `<pin-commit-hash-here>`

We vendor only the model architecture and weights. Training code is not included. Full credit to the original authors:

> Hang Guo, Yong Guo, Yaohua Zha, Yulun Zhang, Wenbo Li, Tao Dai, Shu-Tao Xia, Yawei Li. *MambaIR / MambaIRv2*. ECCV 2024 / CVPR 2025.

See [`NOTICES`](./NOTICES) for full attribution and license information.

---

## Contributing

Contributions are very welcome! Please read [`CONTRIBUTING.md`](./CONTRIBUTING.md) before submitting a PR.

Some good first areas:
- ONNX export optimization
- Additional preprocessing options (e.g. tiling for large images)
- Frontend improvements
- Benchmarks and performance profiling

---

## License

This project is licensed under the **Apache 2.0 License** — see [`LICENSE`](./LICENSE) for details.

The vendored MambaIR model code and weights are also released under Apache 2.0 by the original authors.

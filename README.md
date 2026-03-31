<div align="center">

![Header](https://capsule-render.vercel.app/api?type=waving&height=220&color=0:1D2671,100:C33764&text=NER%20Web%20Application&fontAlign=50&fontAlignY=35&fontColor=FFFFFF&desc=BiLSTM%20%2B%20CRF%20%7C%20Flask%20%7C%20TensorFlow&descAlign=50&descAlignY=55&animation=fadeIn)

[![Typing SVG](https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=26&pause=1200&color=00E7FF&center=true&vCenter=true&width=720&lines=🚀+Production-style+NER+Web+App;🎯+BiLSTM+%2B+CRF+sequence+labeling;⚡+Fast+JSON+API+for+entity+extraction;✨+Recruiter-ready+project+showcase)](https://github.com/dinraj910)

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=TensorFlow&logoColor=white)](https://www.tensorflow.org/)
[![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=000)](https://developer.mozilla.org/en-US/docs/Web/JavaScript)
[![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/Guide/HTML/HTML5)
[![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/CSS)

[![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)](#)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](#license)
[![PRs](https://img.shields.io/badge/PRs-Welcome-orange?style=for-the-badge)](#contributing)
[![Maintained](https://img.shields.io/badge/Maintained-Yes-00C853?style=for-the-badge)](#roadmap)

</div>

---

## 📌 Quick Navigation

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Technical Deep Dive](#-technical-deep-dive)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Screenshots](#-screenshots)
- [Configuration](#-configuration)
- [Tech Stack](#-tech-stack)
- [Performance](#-performance)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License](#-license)
- [Author](#-author)
- [Acknowledgments](#-acknowledgments)
- [Show Your Support](#-show-your-support)

---

## 🧭 Overview

| What | Why |
|------|-----|
| Web app and JSON API that performs Named Entity Recognition (NER) using a BiLSTM + CRF model trained on CoNLL-2003. | Quickly demo production-style NER, highlight ML + web full-stack skills, and provide a ready-to-use endpoint for downstream tasks. |
| Server: Flask with preloaded TensorFlow/Keras model, endpoints for predict/examples/health. | Fast responses, single-load model, minimal latency. |
| Frontend: Vanilla JS + modern UI for interactive tagging. | Keep dependencies light while showcasing dynamic UI/UX craftsmanship. |
| Recruiter-ready storytelling with metrics, roadmap, and architecture. | Communicates engineering depth and product thinking at a glance. |

---

## ✨ Features

| ✅ | Feature |
|----|---------|
| ✅ | Token-level BIO tagging with CRF Viterbi decoding |
| ✅ | Entity grouping with counts and per-type breakdown |
| ✅ | Live examples, keyboard shortcuts, loading states |
| ✅ | Clean JSON API (`/predict`, `/examples`, `/health`) |
| ✅ | Frontend annotations, chips, stats bars, token table |
| ✅ | Lightweight stack (Flask + vanilla JS) |
| ✅ | F1 score surfaced from model config for transparency |

---

## 🏗 Architecture

```
          +---------------------------+
          |        Frontend UI        |
          |  HTML / CSS / JS (vanilla)|
          +------------+--------------+
                       |
                       | fetch /predict
                       v
          +------------+--------------+
          |      Flask API (app.py)   |
          |  /predict /examples /health|
          +------------+--------------+
                       |
                       | loads once
                       v
          +------------+--------------+
          |   NERPredictor (Keras)    |
          |  BiLSTM + CRF + Viterbi   |
          +------------+--------------+
                       |
                       | weights/config
                       v
          +------------+--------------+
          |   Model Artifacts (.h5)   |
          |  word2idx / tag2idx JSON  |
          +---------------------------+
```

---

## 🧪 Technical Deep Dive

<details>
<summary>Click to expand</summary>

- **Model**: BiLSTM encoder (stacked) with CRF layer; transition matrix baked in for valid BIO sequences.
- **Inference flow**: text → tokenization → id mapping → padded sequence → BiLSTM → CRF Viterbi → BIO tags → grouped entities.
- **Serving**: Single model load at startup in [app.py](app.py); thread-safe predictor object reused for requests.
- **Validation**: Input length capped (1000 chars), empty checks, defensive error handling with JSON responses.
- **UI/UX**: Animated stats bars, tag chips, keyboard shortcut (Ctrl/Cmd + Enter), smooth scroll to results, loading bar and error box.
- **Config surfacing**: F1 score and tag set displayed from model config for transparency.

</details>

---

## 🗂 Project Structure

```
📁 NER-LSTM-Project
├─ ⚙️ app.py              # Flask routes and API
├─ 🧠 predictor.py        # Model loading + inference helpers
├─ 📄 requirements.txt    # Python dependencies
├─ 📊 evaluation.png      # Model evaluation visual
├─ 📉 training_loss.png   # Training curve
├─ 🗂 model_config.json   # Keras model config
├─ 🗂 word2idx.json       # Vocabulary mapping
├─ 🗂 idx2tag.json        # Tag index mapping
├─ 🗂 tag2idx.json        # Reverse mapping
├─ 🧬 ner_bilstm_crf.weights.h5
├─ 🧬 crf_transition_matrix.npy
├─ 🧾 README.md
├─ 🖼 static/
│  ├─ css/style.css
│  └─ js/main.js
└─ 🧩 templates/
   └─ index.html
```

---

## ⚡ Quick Start

### Prerequisites

- Python 3.9+
- pip / venv recommended

### Installation

```bash
git clone https://github.com/dinraj910/ner-webapp.git
cd ner-webapp
python -m venv .venv
source .venv/Scripts/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place the provided artifacts (weights, config, vocab, tag mappings, CRF matrix) in the project root (already included here).

### Run

```bash
python app.py
# open http://localhost:5000
```

### API Quick Test

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Elon Musk founded SpaceX in California."}'
```

---

## 🖼 Screenshots

![alt text](screenshots/1.png)
![alt text](screenshots/2.png)
![alt text](screenshots/3.png)
![alt text](screenshots/4.png)
![alt text](screenshots/5.png)
![alt text](screenshots/6.png)
![alt text](screenshots/7.png)
![alt text](screenshots/8.png)
![alt text](screenshots/9.png)
![alt text](screenshots/10.png)
![alt text](screenshots/11.png)
![alt text](screenshots/12.png)



---

## 🔧 Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `MODEL_DIR` | Directory containing model weights/config | project root |
| `FLASK_ENV` | Flask env | `development` |
| `PORT` | Server port | `5000` |

---

## 🛠 Tech Stack

| Layer | Tech |
|-------|------|
| Backend | Python, Flask |
| ML | TensorFlow / Keras, BiLSTM + CRF |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Local Flask server |

---

## 📈 Performance

| Metric | Value | Notes |
|--------|-------|-------|
| Test F1 | Surfaced from model config (`predictor.cfg.test_f1`) | From Colab training run |
| Latency | Model loaded once at startup | Fast subsequent inferences |

---

## 🗺 Roadmap

```mermaid
graph TD
  A[Phase 1: Polish] --> B[Add Dockerfile]
  B --> C[Add unit tests]
  C --> D[GPU inference option]
  D --> E[Batch prediction endpoint]
  E --> F[CI/CD pipeline]
```

---

## 🤝 Contributing

1. Fork the repo
2. Create a branch (`feat/awesome-idea`)
3. Commit changes with clear messages
4. Open a PR — contributions and feedback welcome!

---

## 📜 License

MIT License. If you need a different license for your use-case, update this section and the badge above.

---

## 👤 Author

[![GitHub](https://img.shields.io/badge/GitHub-dinraj910-181717?style=for-the-badge&logo=github)](https://github.com/dinraj910)
[![Portfolio](https://img.shields.io/badge/Portfolio-Visit-0A66C2?style=for-the-badge&logo=vercel&logoColor=white)](https://dinrajkdinesh.vercel.app)

Built by **DINRAJ K DINESH** — ML engineer and full-stack developer.

---

## 🙏 Acknowledgments

- CoNLL-2003 dataset for NER
- TensorFlow/Keras for model training
- Flask for lightweight serving

---

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=dinraj910/ner-webapp&type=Date)](https://star-history.com/#dinraj910/ner-webapp)

---

## 💖 Show Your Support

If this project helps you, consider giving it a ⭐, opening a PR, or sharing it with a friend. Your support keeps the momentum going! 🚀

<div align="center">

![Footer](https://capsule-render.vercel.app/api?type=waving&height=160&section=footer&color=0:C33764,100:1D2671)

</div>

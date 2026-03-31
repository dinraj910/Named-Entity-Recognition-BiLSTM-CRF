# 🏷️ NER Web Application
### Named Entity Recognition — BiLSTM + CRF + Flask

A production-style web app that identifies **persons, organisations,
locations, and miscellaneous** entities in any sentence.

---

## Folder Structure

```
ner_webapp/
│
├── app.py                        ← Flask routes
├── predictor.py                  ← Model loading + inference
├── requirements.txt
├── README.md
│
├── model_config.json             ← From Colab notebook ZIP
├── word2idx.json                 ← From Colab notebook ZIP
├── idx2tag.json                  ← From Colab notebook ZIP
├── tag2idx.json                  ← From Colab notebook ZIP
├── ner_bilstm_crf.weights.h5    ← From Colab notebook ZIP
├── crf_transition_matrix.npy    ← From Colab notebook ZIP
│
├── templates/
│   └── index.html               ← Main page
│
└── static/
    ├── css/
    │   └── style.css            ← All styles
    └── js/
        └── main.js              ← Frontend logic
```

---

## Setup

### 1 — Copy model files

Unzip `DINRAJ_NER_BiLSTM_CRF_Deployment.zip` (downloaded from Colab)
and place these files directly in the `ner_webapp/` folder:

```
ner_bilstm_crf.weights.h5
crf_transition_matrix.npy
model_config.json
word2idx.json
idx2tag.json
tag2idx.json
```

### 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### 3 — Run

```bash
python app.py
```

Open `http://localhost:5000` in your browser.

---

## API Endpoints

| Method | Route       | Description                          |
|--------|-------------|--------------------------------------|
| GET    | `/`         | Main web interface                   |
| POST   | `/predict`  | JSON NER prediction                  |
| GET    | `/examples` | List of example sentences            |
| GET    | `/health`   | Model status + config                |

### POST `/predict`

**Request:**
```json
{ "text": "Elon Musk founded SpaceX in California." }
```

**Response:**
```json
{
  "tokens": [
    {"token": "Elon",       "tag": "B-PER", "entity": true},
    {"token": "Musk",       "tag": "I-PER", "entity": true},
    {"token": "founded",    "tag": "O",     "entity": false},
    {"token": "SpaceX",     "tag": "B-ORG", "entity": true},
    {"token": "in",         "tag": "O",     "entity": false},
    {"token": "California", "tag": "B-LOC", "entity": true}
  ],
  "entities": [
    {"text": "Elon Musk",   "label": "PER", "start_token": 0, "end_token": 2},
    {"text": "SpaceX",      "label": "ORG", "start_token": 3, "end_token": 4},
    {"text": "California",  "label": "LOC", "start_token": 5, "end_token": 6}
  ],
  "type_counts": {"PER": 1, "ORG": 1, "LOC": 1},
  "total": 3
}
```

---

## Entity Types

| Tag  | Meaning         | Colour  |
|------|-----------------|---------|
| PER  | Person name     | Pink    |
| ORG  | Organisation    | Green   |
| LOC  | Location        | Blue    |
| MISC | Miscellaneous   | Amber   |

---

## Author

**DINRAJ K DINESH**
- Portfolio: [dinrajkdinesh.vercel.app](https://dinrajkdinesh.vercel.app)
- GitHub: [github.com/dinraj910](https://github.com/dinraj910)

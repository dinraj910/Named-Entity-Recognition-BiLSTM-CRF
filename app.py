"""
NER Web Application — Flask Backend
Author: DINRAJ K DINESH
"""

from flask import Flask, render_template, request, jsonify
from predictor import NERPredictor
import os

app = Flask(__name__)

# ── Load model once at startup ────────────────────────────────────────────────
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
predictor = NERPredictor(MODEL_DIR)
print(f"✅ NER model loaded — F1: {predictor.cfg.get('test_f1', 'N/A')}%")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html',
                           test_f1=predictor.cfg.get('test_f1', 'N/A'),
                           model_info=predictor.cfg.get('framework', 'BiLSTM+CRF'))


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400

    text = data['text'].strip()
    if not text:
        return jsonify({'error': 'Empty text'}), 400
    if len(text) > 1000:
        return jsonify({'error': 'Text too long (max 1000 chars)'}), 400

    try:
        # Get token-level BIO predictions
        tagged      = predictor.predict(text)
        # Get grouped entities
        entities    = predictor.extract_entities(text)
        # Build annotated tokens for highlighting
        tokens_out  = [
            {'token': tok, 'tag': tag, 'entity': tag != 'O'}
            for tok, tag in tagged
        ]

        # Entity type stats
        type_counts = {}
        for e in entities:
            t = e['label']
            type_counts[t] = type_counts.get(t, 0) + 1

        return jsonify({
            'tokens'     : tokens_out,
            'entities'   : entities,
            'type_counts': type_counts,
            'total'      : len(entities),
            'input_text' : text,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/examples', methods=['GET'])
def examples():
    return jsonify([
        "Elon Musk founded SpaceX in Hawthorne, California in 2002.",
        "Apple CEO Tim Cook announced new products at an event in London last Tuesday.",
        "The United Nations headquarters is located in New York City.",
        "Cristiano Ronaldo plays for Al Nassr Football Club in Saudi Arabia.",
        "Google and Microsoft are both competing heavily in the artificial intelligence space.",
        "Barack Obama served as the 44th President of the United States from 2009 to 2017.",
        "Amazon was founded by Jeff Bezos in Bellevue, Washington in July 1994.",
        "The Eiffel Tower is one of the most visited monuments in Paris, France.",
    ])


@app.route('/health')
def health():
    return jsonify({
        'status' : 'ok',
        'model'  : 'BiLSTM+CRF',
        'test_f1': predictor.cfg.get('test_f1', 'N/A'),
        'tags'   : predictor.cfg.get('tag_names', []),
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

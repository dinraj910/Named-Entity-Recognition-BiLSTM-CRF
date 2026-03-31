"""
NER Predictor — loads BiLSTM+CRF model and runs inference
Author: DINRAJ K DINESH
"""

import numpy as np
import json
import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Embedding, Bidirectional, LSTM, Dense,
    TimeDistributed, BatchNormalization, SpatialDropout1D
)


class CRFLayer(tf.keras.layers.Layer):
    """
    Pure TensorFlow CRF layer.
    No tensorflow-addons dependency.
    Works on TF 2.16, 2.17, 2.18, 2.19, 2.20, 2.21+
    """

    def __init__(self, num_tags, **kwargs):
        super().__init__(**kwargs)
        self.num_tags = num_tags

    def build(self, input_shape):
        self.transition_kernel = self.add_weight(
            name        = 'transition_kernel',
            shape       = (self.num_tags, self.num_tags),
            initializer = 'glorot_uniform',
            trainable   = True
        )
        super().build(input_shape)

    def call(self, emissions):
        return emissions

    def viterbi_decode(self, emissions, lengths):
        """
        Viterbi algorithm.
        emissions : numpy (batch, seq_len, num_tags)
        lengths   : list of int
        Returns   : list of lists of tag IDs
        """
        trans    = self.transition_kernel.numpy()
        all_seqs = []

        for b in range(len(lengths)):
            L    = int(lengths[b])
            em   = emissions[b, :L, :]
            dp   = em[0].copy()
            ptrs = []

            for t in range(1, L):
                sc   = dp[:, None] + trans
                ptrs.append(np.argmax(sc, axis=0))
                dp   = np.max(sc, axis=0) + em[t]

            best = int(np.argmax(dp))
            seq  = [best]
            for bp in reversed(ptrs):
                best = int(bp[best])
                seq.append(best)
            seq.reverse()
            all_seqs.append(seq)

        return all_seqs

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'num_tags': self.num_tags})
        return cfg


class NERPredictor:

    def __init__(self, model_dir='.'):
        # Load config
        with open(f'{model_dir}/model_config.json') as f:
            self.cfg = json.load(f)

        # Load vocabulary
        with open(f'{model_dir}/word2idx.json') as f:
            self.word2idx = json.load(f)

        # Load tag mapping
        with open(f'{model_dir}/idx2tag.json') as f:
            self.idx2tag = {int(k): v for k, v in json.load(f).items()}

        self.max_len = self.cfg['max_len']
        self.pad_idx = self.cfg['pad_idx']
        self.unk_idx = self.cfg['unk_idx']
        self.num_tags = self.cfg['num_tags']

        # Rebuild model architecture (must match training architecture)
        C   = self.cfg
        inp = Input(shape=(self.max_len,), dtype='int32')
        x   = Embedding(C['vocab_size'], C['embed_dim'],
                         mask_zero=True)(inp)
        x   = SpatialDropout1D(C['dropout'])(x)
        x   = Bidirectional(
                LSTM(C['lstm_units'], return_sequences=True)
              )(x)
        x   = BatchNormalization()(x)
        x   = Bidirectional(
                LSTM(C['lstm_units'] // 2, return_sequences=True)
              )(x)
        x   = BatchNormalization()(x)
        x   = TimeDistributed(Dense(C['num_tags']))(x)
        self.crf = CRFLayer(C['num_tags'])
        out = self.crf(x)

        self.model = tf.keras.Model(inp, out)
        self.model.load_weights(f'{model_dir}/ner_bilstm_crf.weights.h5')

        # Load CRF transition matrix
        trans = np.load(f'{model_dir}/crf_transition_matrix.npy')
        self.crf.transition_kernel.assign(trans)

    def predict(self, sentence: str):
        """
        Returns list of (token, BIO_tag) tuples.
        """
        tokens = sentence.strip().split()
        ids    = [self.word2idx.get(t.lower(), self.unk_idx)
                  for t in tokens]
        L      = min(len(ids), self.max_len)
        pad    = [self.pad_idx] * (self.max_len - L)
        X      = tf.constant([ids[:L] + pad], dtype=tf.int32)
        em     = self.model(X, training=False)
        preds  = self.crf.viterbi_decode(em.numpy(), [L])
        tags   = [self.idx2tag[i] for i in preds[0]]
        return list(zip(tokens[:L], tags))

    def extract_entities(self, sentence: str):
        """
        Returns list of dicts: {text, label, start_token, end_token}
        """
        tagged   = self.predict(sentence)
        entities = []
        i        = 0

        while i < len(tagged):
            tok, tag = tagged[i]
            if tag.startswith('B-'):
                etype = tag[2:]
                span  = [tok]
                j     = i + 1
                while j < len(tagged) and tagged[j][1] == f'I-{etype}':
                    span.append(tagged[j][0])
                    j += 1
                entities.append({
                    'text'        : ' '.join(span),
                    'label'       : etype,
                    'start_token' : i,
                    'end_token'   : j,
                })
                i = j
            else:
                i += 1

        return entities

import numpy as np, json, tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Embedding, Bidirectional, LSTM, Dense,
    TimeDistributed, BatchNormalization, SpatialDropout1D)

class CRFLayer(tf.keras.layers.Layer):
    def __init__(self, num_tags, **kw):
        super().__init__(**kw)
        self.num_tags = num_tags
    def build(self, _):
        self.transition_kernel = self.add_weight(
            "transition_kernel", (self.num_tags, self.num_tags),
            initializer="glorot_uniform", trainable=True)
        super().build(_)
    def call(self, x): return x
    def viterbi_decode(self, emissions, lengths):
        trans = self.transition_kernel.numpy()
        seqs  = []
        for b in range(len(lengths)):
            L  = int(lengths[b])
            em = emissions[b, :L, :]
            dp = em[0].copy(); ptrs = []
            for t in range(1, L):
                sc = dp[:, None] + trans
                ptrs.append(np.argmax(sc, axis=0))
                dp = np.max(sc, axis=0) + em[t]
            best = int(np.argmax(dp)); seq = [best]
            for bp in reversed(ptrs):
                best = int(bp[best]); seq.append(best)
            seq.reverse(); seqs.append(seq)
        return seqs
    def get_config(self):
        c = super().get_config()
        c["num_tags"] = self.num_tags
        return c

class NERPredictor:
    def __init__(self, d="."):
        with open(f"{d}/model_config.json") as f:
            self.cfg = json.load(f)
        with open(f"{d}/word2idx.json") as f:
            self.w2i = json.load(f)
        with open(f"{d}/idx2tag.json") as f:
            self.i2t = {int(k): v for k, v in json.load(f).items()}
        C = self.cfg
        inp = Input(shape=(C["max_len"],), dtype="int32")
        x = Embedding(C["vocab_size"], C["embed_dim"], mask_zero=True)(inp)
        x = SpatialDropout1D(C["dropout"])(x)
        x = Bidirectional(LSTM(C["lstm_units"], return_sequences=True))(x)
        x = BatchNormalization()(x)
        x = Bidirectional(LSTM(C["lstm_units"]//2, return_sequences=True))(x)
        x = BatchNormalization()(x)
        x = TimeDistributed(Dense(C["num_tags"]))(x)
        self.crf = CRFLayer(C["num_tags"])
        out = self.crf(x)
        self.model = tf.keras.Model(inp, out)
        self.model.load_weights(f"{d}/ner_bilstm_crf.weights.h5")
        t = np.load(f"{d}/crf_transition_matrix.npy")
        self.crf.transition_kernel.assign(t)

    def predict(self, sentence):
        toks = sentence.strip().split()
        ids  = [self.w2i.get(t.lower(), self.cfg["unk_idx"]) for t in toks]
        L    = min(len(ids), self.cfg["max_len"])
        pad  = [self.cfg["pad_idx"]] * (self.cfg["max_len"] - L)
        X    = tf.constant([ids[:L] + pad], dtype=tf.int32)
        em   = self.model(X, training=False)
        tags = [self.i2t[i] for i in
                self.crf.viterbi_decode(em.numpy(), [L])[0]]
        return list(zip(toks[:L], tags))

    def extract_entities(self, sentence):
        tagged = self.predict(sentence)
        ents = []; i = 0
        while i < len(tagged):
            tok, tag = tagged[i]
            if tag.startswith("B-"):
                et = tag[2:]; span = [tok]; j = i + 1
                while j < len(tagged) and tagged[j][1] == f"I-{et}":
                    span.append(tagged[j][0]); j += 1
                ents.append({"text": " ".join(span), "label": et})
                i = j
            else: i += 1
        return ents

if __name__ == "__main__":
    p = NERPredictor(".")
    for s in ["Elon Musk founded SpaceX in California.",
              "Apple CEO Tim Cook visited London last week."]:
        print(s)
        for e in p.extract_entities(s):
            print(f"  {e['text']} -> {e['label']}")
        print()

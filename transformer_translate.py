"""
English -> Hindi translation with a tiny PyTorch Transformer (beginner-friendly).

How it works, in one line:
  English characters -> Encoder reads them -> Decoder writes Hindi characters
  one by one, using attention to look back at the English sentence.

Run it:
  python transformer_translate.py            # trains on the built-in toy data, then translates

For REAL translation quality you need thousands of pairs. Put your own CSV
with columns  english,hindi  next to this file and run:
  python transformer_translate.py pairs.csv
(download free parallel sentences: https://tatoeba.org/downloads/  ->  "hin" + "eng")
"""
import csv
import math
import random
import sys

import torch
import torch.nn as nn

# ---------------------------------------------------------------- setup
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Built-in toy pairs so the script runs anywhere, instantly.
# (It will memorise these -- that's fine for learning the mechanics.)
TOY_PAIRS = [
    ("hello", "नमस्ते"), ("thank you", "धन्यवाद"), ("how are you", "आप कैसे हैं"),
    ("good morning", "सुप्रभात"), ("good night", "शुभ रात्रि"), ("water", "पानी"),
    ("food", "खाना"), ("house", "घर"), ("friend", "दोस्त"), ("book", "किताब"),
    ("i love india", "मुझे भारत से प्यार है"), ("this is good", "यह अच्छा है"),
    ("he is my friend", "वह मेरा दोस्त है"), ("she is happy", "वह खुश है"),
    ("where is the house", "घर कहाँ है"), ("give me water", "मुझे पानी दो"),
    ("i want food", "मुझे खाना चाहिए"), ("the sun is hot", "सूरज गर्म है"),
    ("the moon is cold", "चाँद ठंडा है"), ("come here", "यहाँ आओ"),
    ("go there", "वहाँ जाओ"), ("sit down", "बैठ जाओ"), ("stand up", "खड़े हो जाओ"),
    ("open the book", "किताब खोलो"), ("close the door", "दरवाज़ा बंद करो"),
    ("what is your name", "तुम्हारा नाम क्या है"), ("my name is krishna", "मेरा नाम कृष्ण है"),
    ("i am a student", "मैं एक छात्र हूँ"), ("we are friends", "हम दोस्त हैं"),
    ("see you tomorrow", "कल मिलते हैं"),
]

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = [PAD, SOS, EOS, UNK]


def load_pairs(path=None):
    """Load english,hindi pairs from CSV, or fall back to the toy data."""
    if not path:
        return TOY_PAIRS
    with open(path, encoding="utf-8") as f:
        return [(r["english"].strip(), r["hindi"].strip())
                for r in csv.DictReader(f) if r["english"] and r["hindi"]]


# ---------------------------------------------------------------- vocab
# Character-level: every single character (incl. Hindi letters) is one token.
# Simple to understand; real systems use BPE/subwords instead.
class Vocab:
    def __init__(self, pairs, side):
        chars = sorted({ch for pair in pairs for ch in pair[side]})
        self.tokens = SPECIALS + chars
        self.stoi = {t: i for i, t in enumerate(self.tokens)}
        self.itos = {i: t for t, i in self.stoi.items()}

    def encode(self, text, add_specials=False):
        ids = [self.stoi.get(ch, self.stoi[UNK]) for ch in text]
        return ([self.stoi[SOS]] + ids + [self.stoi[EOS]]) if add_specials else ids

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids
                       if self.itos[i] not in (PAD, SOS, EOS))

    def __len__(self):
        return len(self.tokens)


def make_batch(pairs, src_vocab, tgt_vocab):
    """Turn pairs into padded tensors: src [B, S], tgt_in [B, T], tgt_out [B, T]."""
    max_src = max(len(s) for s, _ in pairs)
    max_tgt = max(len(t) for _, t in pairs) + 2  # + SOS/EOS
    B = len(pairs)
    src = torch.full((B, max_src), src_vocab.stoi[PAD], dtype=torch.long)
    tgt_in = torch.full((B, max_tgt), tgt_vocab.stoi[PAD], dtype=torch.long)
    tgt_out = torch.full((B, max_tgt), tgt_vocab.stoi[PAD], dtype=torch.long)
    for i, (s, t) in enumerate(pairs):
        s_ids = src_vocab.encode(s)
        t_ids = tgt_vocab.encode(t, add_specials=True)   # SOS ... EOS
        src[i, :len(s_ids)] = torch.tensor(s_ids)
        tgt_in[i, :len(t_ids) - 1] = torch.tensor(t_ids[:-1])  # input:  SOS ...
        tgt_out[i, :len(t_ids) - 1] = torch.tensor(t_ids[1:])  # target: ... EOS
    return src.to(DEVICE), tgt_in.to(DEVICE), tgt_out.to(DEVICE)


# ---------------------------------------------------------------- model
class PositionalEncoding(nn.Module):
    """Adds a sine-wave 'position signal' so the model knows word order.
    (Attention alone sees a bag of characters -- position must be injected.)"""

    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class Translator(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=128):
        super().__init__()
        self.d_model = d_model
        self.src_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=0)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model, padding_idx=0)
        self.pos = PositionalEncoding(d_model)
        # PyTorch's ready-made Transformer: encoder + decoder + attention inside.
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=4, num_encoder_layers=2,
            num_decoder_layers=2, dim_feedforward=256, batch_first=True)
        self.out = nn.Linear(d_model, tgt_vocab_size)

    def forward(self, src, tgt_in):
        src_mask = src == 0                     # True where padding
        tgt_mask = tgt_in == 0
        causal = nn.Transformer.generate_square_subsequent_mask(
            tgt_in.size(1), device=tgt_in.device)  # decoder can't peek ahead
        memory = self.transformer.encoder(
            self.pos(self.src_emb(src) * math.sqrt(self.d_model)),
            src_key_padding_mask=src_mask)
        hidden = self.transformer.decoder(
            self.pos(self.tgt_emb(tgt_in) * math.sqrt(self.d_model)),
            memory, tgt_mask=causal,
            tgt_key_padding_mask=tgt_mask, memory_key_padding_mask=src_mask)
        return self.out(hidden)

    @torch.no_grad()
    def translate(self, sentence, src_vocab, tgt_vocab, max_len=64):
        """Greedy decoding: predict one Hindi character at a time."""
        self.eval()
        src = torch.tensor([src_vocab.encode(sentence)], dtype=torch.long).to(DEVICE)
        tgt = [tgt_vocab.stoi[SOS]]
        for _ in range(max_len):
            logits = self.forward(src, torch.tensor([tgt]).to(DEVICE))
            next_id = logits[0, -1].argmax().item()
            if next_id == tgt_vocab.stoi[EOS]:
                break
            tgt.append(next_id)
        return tgt_vocab.decode(tgt[1:])


# ---------------------------------------------------------------- train + demo
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    pairs = load_pairs(path)
    print(f"Pairs: {len(pairs)} | Device: {DEVICE}")

    src_vocab, tgt_vocab = Vocab(pairs, 0), Vocab(pairs, 1)
    print(f"English chars: {len(src_vocab)} | Hindi chars: {len(tgt_vocab)}")

    model = Translator(len(src_vocab), len(tgt_vocab)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)  # 0 = <pad>

    epochs = 400 if len(pairs) <= 100 else 30
    for epoch in range(epochs):
        model.train()
        random.shuffle(pairs)
        src, tgt_in, tgt_out = make_batch(pairs, src_vocab, tgt_vocab)
        logits = model(src, tgt_in)
        loss = loss_fn(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"epoch {epoch + 1:4d}  loss {loss.item():.4f}")

    print("\n--- translations (toy data: memorised, not generalised) ---")
    for eng, hin in TOY_PAIRS[:8]:
        print(f"EN: {eng:22s} -> HI: {model.translate(eng, src_vocab, tgt_vocab)}")
    print("\nTry your own:")
    for eng in ["hello", "i love india", "good morning"]:
        print(f"EN: {eng:22s} -> HI: {model.translate(eng, src_vocab, tgt_vocab)}")


if __name__ == "__main__":
    main()

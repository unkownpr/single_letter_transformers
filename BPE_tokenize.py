from __future__ import annotations
import json
from collections import Counter


# ===========================================================================
# Yardımcı fonksiyonlar (HAZIR) — train/encode bunları kullanır
# ===========================================================================
def _get_pair_counts(ids: list[int]) -> Counter:
    """Dizideki komşu (a, b) token çiftlerini say.

    ids: metnin tamamı id dizisi, ör. [5, 1, 12, 1, 12, 9]
    döner: Counter{(a, b): kaç kez}, ör. Counter{(1, 12): 2, (5, 1): 1, ...}
    """
    counts: Counter = Counter()
    for a, b in zip(ids, ids[1:]):
        counts[(a, b)] += 1
    return counts


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Dizide `pair` her geçtiğinde `new_id` ile değiştir.

    ör. ids=[1,12,1,12,5], pair=(1,12), new_id=30 -> [30, 30, 5]
    """
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


# ===========================================================================
# BPETokenizer
# ===========================================================================
class BPETokenizer:
    def __init__(self, itos: dict[int, str], merges: dict[tuple[int, int], int]):
        """
        itos   : id -> token string (vocab). Tek karakterler + öğrenilen birleşimler.
        merges : (a, b) -> new_id, ÇIKARILMA SIRASINDA. encode bu sırayı kullanır.
        """
        self.itos = itos
        self.stoi = {t: i for i, t in itos.items()}      # token string -> id
        self.merges = merges
        self.vocab_size = len(itos)

    # ---------------------------------------------------------------- train
    @classmethod
    def from_file(cls, path: str, vocab_size: int = 80) -> "BPETokenizer":
        text = open(path, encoding="utf-8").read()
        return cls.train(text, vocab_size)

    @classmethod
    def train(cls, text: str, vocab_size: int) -> "BPETokenizer":
        """Metinden BPE öğren. vocab_size = hedef sözlük boyutu.

        ADIMLAR (SEN DOLDUR):
        1) BAŞLANGIÇ ALFABESİ: sorted(set(text)) -> itos = {0: char0, 1: char1, ...}
           (boşluk, noktalama, "\n" hepsi dahil). stoi tersini __init__ kurar,
           ama burada geçici bir stoi kurup ids hesaplaman lazım (aşağı bak).
        2) TÜM METİN TEK DİZİ: stoi = {c: i for i, c in itos.items()};
           ids = [stoi[c] for c in text]
        3) MERGE DÖNGÜSÜ: len(itos) < vocab_size olduğu sürece:
             a) counts = _get_pair_counts(ids)
             b) counts boşsa dur (birleşecek çift kalmadı).
             c) pair = counts.most_common(1)[0][0]        # en sık çift
             d) new_id = len(itos); itos[new_id] = itos[pair[0]] + itos[pair[1]]
             e) merges[pair] = new_id
             f) ids = _merge(ids, pair, new_id)
        4) return cls(itos, merges)
        """
        # 1) başlangıç alfabesi: metindeki tüm tek karakterler
        itos = {i: c for i, c in enumerate(sorted(set(text)))}
        stoi = {c: i for i, c in itos.items()}

        # 2) tüm metin tek id dizisi
        ids = [stoi[c] for c in text]

        # 3) merge döngüsü: hedef vocab'a kadar en sık çifti birleştir
        merges: dict[tuple[int, int], int] = {}
        while len(itos) < vocab_size:
            counts = _get_pair_counts(ids)
            if not counts:                             # birleşecek çift kalmadı
                break
            pair = counts.most_common(1)[0][0]         # en sık komşu çift
            new_id = len(itos)                         # yeni token'a sıradaki id
            itos[new_id] = itos[pair[0]] + itos[pair[1]]
            merges[pair] = new_id                      # sırayı sakla (encode kullanır)
            ids = _merge(ids, pair, new_id)            # dizide çifti yeni id ile değiştir

        return cls(itos, merges)

    # --------------------------------------------------------------- encode
    def encode(self, text: str) -> list[int]:
        """Metni id dizisine çevir.

        ADIMLAR (SEN DOLDUR):
        - ids = [self.stoi[c] for c in text]
        - merges'i ÇIKARILMA SIRASINDA uygula:
              for pair, new_id in self.merges.items():
                  ids = _merge(ids, pair, new_id)
        - return ids
        (Eğitimde görülmeyen karakter gelirse self.stoi[c] KeyError verir —
        ödev notu: gerçekte <unk> ya da byte-level ile çözülür. Bizde aynı
        metni encode ettiğimiz için sorun olmaz.)
        """
        ids = [self.stoi[c] for c in text]             # önce karakterlere böl
        for pair, new_id in self.merges.items():       # merges ÖĞRENİLME SIRASINDA
            ids = _merge(ids, pair, new_id)            # aynı birleşimleri uygula
        return ids

    # --------------------------------------------------------------- decode
    def decode(self, ids: list[int]) -> str:
        """id dizisini metne çevir.

        ADIM (SEN DOLDUR): "".join(self.itos[i] for i in ids)
        """
        return "".join(self.itos[i] for i in ids)      # her id → token string, birleştir

    # ----------------------------------------------------- save / load (HAZIR)
    def save(self, path: str) -> None:
        """merges + vocab'ı JSON'a yaz."""
        data = {
            "itos": {str(i): t for i, t in self.itos.items()},
            "merges": [[a, b, nid] for (a, b), nid in self.merges.items()],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        data = json.load(open(path, encoding="utf-8"))
        itos = {int(i): t for i, t in data["itos"].items()}
        merges = {(a, b): nid for a, b, nid in data["merges"]}
        return cls(itos, merges)

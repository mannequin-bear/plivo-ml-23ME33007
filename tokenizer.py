"""
Codepoint-level tokenizer with byte-level fallback.

This tokenizer is trained on a given corpus and can encode arbitrary UTF-8 text.
It is lossless, meaning decode(encode(text)) == text.

The tokenizer is loaded via the `load()` function, which looks for a trained
model file (e.g., 'bpe_tokenizer.model'). If the corpus is not found, it falls
back to the simple ByteTokenizer to ensure compatibility.
"""
import os


# --- Tokenizer Classes ---

class ByteTokenizer:
    """A fallback tokenizer that encodes text as raw UTF-8 bytes."""
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")


class CodePointTokenizer:
    """A codepoint-level tokenizer with byte-level fallback."""

    def __init__(self):
        # c_to_i maps characters to their token IDs
        self.c_to_i = {}
        # i_to_s maps token IDs to characters (for codepoints) or bytes (for byte fallback)
        self.i_to_s = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self):
        return len(self.i_to_s)

    def build_from_corpus(self, text):
        """Builds vocabulary from the unique characters in the corpus."""
        unique_chars = sorted(list(set(text)))
        for char in unique_chars:
            # Every unique character gets its own token ID, starting from 256
            if char not in self.c_to_i:
                token_id = len(self.i_to_s)
                self.c_to_i[char] = token_id
                self.i_to_s[token_id] = char

    def encode(self, text):
        """Encodes a string into a list of token IDs."""
        ids = []
        for char in text:
            if char in self.c_to_i:
                ids.append(self.c_to_i[char])
            else:
                # Fallback to byte-level encoding for out-of-vocabulary characters
                ids.extend(list(char.encode('utf-8')))
        return ids

    def decode(self, ids):
        """Decodes a list of token IDs back into a string."""
        byte_buffer = []
        text = ""
        for i in ids:
            token = self.i_to_s.get(i)
            if isinstance(token, str):
                if byte_buffer:
                    text += bytes(byte_buffer).decode('utf-8', errors='replace')
                    byte_buffer = []
                text += token
            elif isinstance(token, bytes):
                byte_buffer.append(token[0])

        if byte_buffer:
            text += bytes(byte_buffer).decode('utf-8', errors='replace')

        return text


def load(path=None):
    """Loads a CodePointTokenizer built from the training corpus."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    corpus_path = os.path.join(base_dir, "..", "data", "train_corpus.txt")

    if not os.path.exists(corpus_path):
        print(f"Warning: Corpus not found at '{corpus_path}'. Falling back to ByteTokenizer.")
        return ByteTokenizer()

    print(f"Building codepoint tokenizer from corpus: {corpus_path}")
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CodePointTokenizer()
    tokenizer.build_from_corpus(text)
    return tokenizer
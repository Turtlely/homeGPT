# Takes in a token and outputs an embedding vector
import numpy as np

class Embedding:
    def __init__(self, wte, wpe, n_embd=768):
        self.n_embd = n_embd # Embedding dimension
        self.wte = wte # token embedding matrix
        self.wpe = wpe # positional embedding matrix
    
    def embedToken(self, tid, i):
        # tid = Token ID
        # i = position of token in sequence
        return self.wte[tid] + self.wpe[i]
    
    def embedTokens(self, l):
        # l is a list( of token IDs
        i = np.arange(len(l))
        return self.wte[l] + self.wpe[i]
    
if __name__ == "__main__":
    n_vocab = 100
    n_embd = 768
    n_ctx = 1024
    wte = np.random.normal(0, 1, (n_vocab, n_embd))
    wpe = np.random.normal(0, 1, (n_ctx, n_embd))

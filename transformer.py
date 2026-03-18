import numpy as np
import matplotlib.pyplot as plt

class GPT2Transformer:
    def __init__(self, W_q, W_k, W_v, W_o, W_1, W_2, ln_g, ln_b, B_q, B_k, B_v, B_o, B_1, B_2, n_embd=768, n_head=12, layer_norm_epsilon= 1e-05, verbose=True):
        # Critical dimensions (from config file)
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_embd_head = int(self.n_embd/self.n_head) # Embedding dimension of each block, also called d_k
        self.layer_norm_epsilon = layer_norm_epsilon

        # Attention block weights
        self.W_q = W_q
        self.W_k = W_k
        self.W_v = W_v
        self.W_o = W_o
        self.B_q = B_q
        self.B_k = B_k
        self.B_v = B_v
        self.B_o = B_o
        # Feedforward layer weights
        self.W_1 = W_1
        self.W_2 = W_2
        self.B_1 = B_1
        self.B_2 = B_2

        # Layer normalization weights
        self.ln_g = ln_g
        self.ln_b = ln_b

        # Debug
        self.verbose = verbose

    def normalize(self, x, gamma, beta):
        x_norm = (x-np.mean(x, axis=-1, keepdims=True))/np.sqrt(np.var(x, axis=-1, keepdims=True) + self.layer_norm_epsilon)
        return gamma * x_norm + beta

    def softmax(self, x):
        e = np.exp(x-np.max(x, axis=-1, keepdims=True))
        return e/e.sum(axis=-1, keepdims=True)
    
    def GeLU(self, x):
        return 0.5 * x * (1+np.tanh(np.sqrt(2/np.pi) * (x+0.044715*x**3)))

    def vprint(self, *args, **kwargs):
        if self.verbose:
            print(*args, **kwargs)

    def TransformerBlock(self, X):   
        # Input matrix X (n_token rows, n_embd) n_token is how many tokens are in the input text, and n_embd is the embedding dimension

        n_token = X.shape[0]
        self.vprint("Input embedded token matrix shape: ", X.shape)

        '''
        Layer Normalization
        '''
        X_input = X
        X = self.normalize(X, self.ln_g[0], self.ln_b[0])

        '''
        MultiHead Attention Block
        '''
        # Products
        Q = [X@w_q + b_q for w_q, b_q in zip(self.W_q, self.B_q)]
        K = [X@w_k + b_k for w_k, b_k in zip(self.W_k, self.B_k)]
        V = [X@w_v + b_v for w_v, b_v in zip(self.W_v, self.B_v)]

        self.vprint("Key matrix shape: ", K[0].shape)
        self.vprint("Query matrix shape: ", Q[0].shape)

        # For each attention head
        _mask = np.triu(np.ones((n_token, n_token)), k=1) * -1e9 # Causal mask
        A = [self.softmax(q@np.transpose(k)/np.sqrt(self.n_embd_head) + _mask) for q,k in zip(Q,K)]

        self.vprint("Attention matrix shape: ", A[0].shape)

        Z = [a@v for a,v in zip(A,V)]

        self.vprint("Z matrix shape: ", Z[0].shape)

        Z_concat = np.concatenate(Z, axis=-1)

        self.vprint("Z_concat matrix shape: ", Z_concat.shape)

        delta_embedding = Z_concat @ self.W_o + self.B_o

        self.vprint("delta embeddings shape: ", delta_embedding.shape)

        '''
        Residual addition
        '''
        X_residual = X_input + delta_embedding
        X_input2 = X_residual

        self.vprint("New input embedded token matrix shape: ", X_residual.shape)

        '''
        Layer Normalization
        '''
        X_residual = self.normalize(X_residual, self.ln_g[1], self.ln_b[1])

        '''
        Multilayer Perceptron
        '''
        # Projection of the token embedding vector into a higher dimensional space
        X_ff_1 = X_residual@self.W_1 + self.B_1

        self.vprint("X_ff_1 matrix shape: ", X_ff_1.shape)

        # Apply GeLU activation in this higher dimensional space
        X_ff_1 = self.GeLU(X_ff_1)

        # Projection back down into the embedding space
        X_ff_2 = X_ff_1@self.W_2 + self.B_2

        self.vprint("X_ff_2 matrix shape: ", X_ff_2.shape)

        '''
        Residual addition
        '''
        ff_residual = X_input2 + X_ff_2

        '''
        Output
        '''
        return ff_residual
    
if __name__ == "__main__":
    # Basic default params
    n_embd=768
    n_head=12
    n_embd_head = int(n_embd/n_head)

    # Initialize test weights
    # Attention block matrices
    W_q = [np.random.normal(0, 1, (n_embd, n_embd_head)) for _ in range(n_head)]
    W_k = [np.random.normal(0, 1, (n_embd, n_embd_head)) for _ in range(n_head)]
    W_v = [np.random.normal(0, 1, (n_embd, n_embd_head)) for _ in range(n_head)]
    W_o = np.random.normal(0, 1, (n_embd, n_embd))
    B_q = [np.random.normal(0,1, n_embd_head) for _ in range(n_head)]
    B_k = [np.random.normal(0,1, n_embd_head) for _ in range(n_head)]
    B_v = [np.random.normal(0,1, n_embd_head) for _ in range(n_head)]
    B_o = np.random.normal(0, 1, n_embd)

    # Feedforward layer matrices
    W_1 = np.random.normal(0, 1, (n_embd, 4*n_embd))
    W_2 = np.random.normal(0, 1, (4*n_embd, n_embd))
    B_1 = np.random.normal(0, 1, 4*n_embd)
    B_2 = np.random.normal(0, 1, n_embd)

    # Layer normalization
    ln_g = [np.ones(n_embd), np.ones(n_embd)]
    ln_b = [np.zeros(n_embd), np.zeros(n_embd)]

    # Create test input
    n_token = 10
    X_test = np.ones((n_token, n_embd))

    # Initialize Transformer block
    Transformer = GPT2Transformer(W_q, W_k, W_v, W_o, W_1, W_2, ln_g, ln_b, B_q, B_k, B_v, B_o, B_1, B_2, verbose=False)

    # Output result
    out = Transformer.TransformerBlock(X_test)

    print(out.shape)
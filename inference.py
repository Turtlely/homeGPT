import numpy as np
from tokenizer import Tokenizer
from embedding import Embedding
from transformer import GPT2Transformer

# Config Params
n_vocab = 50257
n_embd = 768
n_ctx = 1024
n_head=12
n_embd_head = int(n_embd/n_head)
layer_norm_epsilon= 1e-05
bos_token_id = 50256
max_length = 50
temperature = 1

# Layer normalization
def normalize(x, gamma, beta):
    x_norm = (x-np.mean(x, axis=-1, keepdims=True))/np.sqrt(np.var(x, axis=-1, keepdims=True) + layer_norm_epsilon)
    return gamma * x_norm + beta

# Softmax
def softmax(x):
    e = np.exp(x-np.max(x, axis=-1, keepdims=True))
    return e/e.sum(axis=-1, keepdims=True)

# Import weights
weights = np.load("model/gpt2_weights.npz")

# Initialize tokenizer
t = Tokenizer()

# Initializer embedding layer
wte = weights['wte.weight']
wpe = weights['wpe.weight']
e = Embedding(wte, wpe)

 # Initialize all 12 transformer blocks
transformers = []
for i in range(12):
    c_attn_weight = weights[f'h.{i}.attn.c_attn.weight']
    W_q_full, W_k_full, W_v_full = np.split(c_attn_weight, 3, axis=1)
    c_attn_bias = weights[f'h.{i}.attn.c_attn.bias']
    B_q_full, B_k_full, B_v_full = np.split(c_attn_bias, 3)  # each (768,)

    W_q_i = np.split(W_q_full, n_head, axis=1)
    W_k_i = np.split(W_k_full, n_head, axis=1)
    W_v_i = np.split(W_v_full, n_head, axis=1)
    W_o_i = weights[f"h.{i}.attn.c_proj.weight"]
    B_q_i = np.split(B_q_full, n_head)
    B_k_i = np.split(B_k_full, n_head)
    B_v_i = np.split(B_v_full, n_head)
    B_o_i = weights[f"h.{i}.attn.c_proj.bias"]

    W_1_i = weights[f"h.{i}.mlp.c_fc.weight"]
    W_2_i = weights[f"h.{i}.mlp.c_proj.weight"]
    B_1_i = weights[f"h.{i}.mlp.c_fc.bias"]
    B_2_i = weights[f"h.{i}.mlp.c_proj.bias"]

    ln_g_i = [weights[f"h.{i}.ln_1.weight"], weights[f"h.{i}.ln_2.weight"]]
    ln_b_i = [weights[f"h.{i}.ln_1.bias"], weights[f"h.{i}.ln_2.bias"]]

    transformer_i = GPT2Transformer(W_q_i, W_k_i, W_v_i, W_o_i, W_1_i, W_2_i, ln_g_i, ln_b_i, B_q_i, B_k_i, B_v_i, B_o_i, B_1_i, B_2_i, verbose=False)
    transformers.append(transformer_i)

# Initialize final normalization layer
ln_f_g = weights['ln_f.weight']
ln_f_b = weights['ln_f.bias']

'''
# Initialize tokenizer
t = Tokenizer()

# Initializer embedding layer
wte = np.random.normal(0, 1, (n_vocab, n_embd))
wpe = np.random.normal(0, 1, (n_ctx, n_embd))
e = Embedding(wte, wpe)

 # Initialize all 12 transformer blocks
transformers = []
for i in range(12):
    W_q_i = [np.random.normal(0, 1, (n_embd, n_embd_head)) for _ in range(n_head)]
    W_k_i = [np.random.normal(0, 1, (n_embd, n_embd_head)) for _ in range(n_head)]
    W_v_i = [np.random.normal(0, 1, (n_embd, n_embd_head)) for _ in range(n_head)]
    W_o_i = np.random.normal(0, 1, (n_embd, n_embd))
    W_1_i = np.random.normal(0, 1, (n_embd, 4*n_embd))
    W_2_i = np.random.normal(0, 1, (4*n_embd, n_embd))
    ln_g_i = [np.ones(n_embd), np.ones(n_embd)]
    ln_b_i = [np.zeros(n_embd), np.zeros(n_embd)]
    transformer_i = GPT2Transformer(W_q_i, W_k_i, W_v_i, W_o_i, W_1_i, W_2_i, ln_g_i, ln_b_i, verbose=False)
    transformers.append(transformer_i)

# Initialize final normalization layer
ln_f_g = np.ones(n_embd)
ln_f_b = np.zeros(n_embd)
'''

# Seed text
prefix = "Artificial intelligence (AI) is the capability of"
print(prefix)
counter = 0
while counter < max_length:

    # Tokenizing
    token_list = t.tokenize(prefix)
    #print(token_list)

    # Embedding
    X0 = e.embedTokens(token_list)
    #print(X0.shape)
    
    # Run through all 12 blocks
    X = X0
    for transformer in transformers:
        X = transformer.TransformerBlock(X)
    #print(X.shape)

    # Final Normalization Layer
    X = normalize(X, ln_f_g, ln_f_b)

    # Linear Projection
    W_o = wte.T
    X = X @ W_o
    #print(X.shape)

    logits = X[-1]
    token_distribution = softmax(logits/temperature)
    #print(token_distribution[:10])

    # Pick random word from distribution
    next_token = np.random.choice(np.arange(n_vocab), p=token_distribution)
    #next_token = np.argmax(token_distribution)
    #print(next_token)
    if next_token == bos_token_id:
        break

    # Convert that token to a word
    next_word = t.untokenize(next_token)
    #print(next_word)
    prefix+=next_word
    counter += 1

    print(next_word, end="", flush=True)  # just print the new token
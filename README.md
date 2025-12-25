***
# **eduGPT: Character-Level Transformer Language Model**

## **Project Overview**

**eduGPT** is a compact yet technically faithful implementation of a **Generative Pre-trained Transformer (GPT)** designed for **character-level language modeling**, consisting of approximately **25.4 million trainable parameters**.

The project is implemented using **PyTorch** and is intentionally kept lightweight to help learners understand how transformer-based language models work internally, without relying on high-level abstraction libraries or APIs.

Unlike word-level language models, **eduGPT operates at the character level**, learning **spelling, punctuation, formatting, dialogue structure, and stylistic patterns** directly from raw text. The model is trained on the **tiny Shakespeare dataset** and learns to predict the next character given a fixed-length context.

This makes eduGPT well-suited as an **educational and experimental project**, connecting theoretical transformer concepts with hands-on implementation.

***

<div style="text-align: center;">
  <img src="./image.png" alt="Preview" style="width: 64%;">
</div>

## **Academic Foundations and Inspirations**

The architecture and design choices of eduGPT are inspired by the following foundational research works:

- **Attention Is All You Need** – Vaswani et al. (2017)(https://arxiv.org/pdf/1706.03762):
	- Introduced the transformer architecture based entirely on **self-attention**, enabling parallel sequence processing and efficient modeling of long-range dependencies.
- **Deep Residual Learning for Image Recognition** – He et al. (2015)(https://arxiv.org/pdf/1512.03385):
	- Proposed **residual (skip) connections**, which help stabilize deep neural networks and improve gradient flow.
- **Layer Normalization** – Ba et al. (2016)(https://arxiv.org/pdf/1607.06450):
	- Introduced **layer normalization** to stabilize training by normalizing activations across feature dimensions.
- **Improving Neural Networks by Preventing Co-Adaptation of Feature Detectors** – Hinton et al. (2012)(https://arxiv.org/pdf/1207.0580):
	- Proposed **dropout** as a regularization technique to reduce overfitting and improve generalization.

***

## **Core Concepts**

### **Transformer Architecture**
- Uses **self-attention** instead of recurrence or convolution.
- Processes entire sequences in **parallel**, improving training efficiency.
- Built by stacking multiple **transformer blocks**.

### **Self-Attention**
- Allows each character in a sequence to **attend to all other characters**.
- Captures **long-range dependencies** effectively.
- Implemented using **multi-head attention**, where each head focuses on different relationships.

### **Feed-Forward Networks**
- Applied independently to each token after attention.
- Expands representational capacity using a **hidden layer**.

	- Uses **ReLU activation** for non-linearity.

### **Positional Embeddings**
- Transformers do not inherently understand order.
- **Learnable positional embeddings** are added to token embeddings to encode sequence position.

### **Layer Normalization and Residual Connections**
- Improve training **stability** and **convergence**.
- Enable **deeper networks** without vanishing gradients.

***

## **Hyperparameters**

- **batch_size** – Number of sequences processed in parallel
- **block_size** – Maximum context length
- **max_iters** – Total training iterations
- **eval_interval** – Frequency of evaluation
- **eval_iters** – Number of evaluation batches
- **learning_rate** – Optimizer learning rate
- **fwd_mul** – Feed-forward layer expansion factor
- **n_heads** – Number of attention heads
- **n_layers** – Number of transformer blocks
- **n_embd** – Embedding dimension
- **dropout** – Dropout probability

***

## **Model Components**

### **Head**
- Implements a single self-attention head that computes **scaled dot-product attention**.

### **MultiHeadAttention**
- Runs multiple attention heads in parallel, concatenates their outputs, and projects them back into the embedding space.

### **FeedForward**

A position-wise neural network applied independently to each character embedding.

### **Block**
- A complete transformer block consisting of:
	- Multi-head self-attention
	- Feed-forward network
	- Residual connections
	- Layer normalization

### **CharacterLevelLanguageModel**
- The main model that includes:
	- Token and positional embeddings
	- A stack of transformer blocks
	- Final linear layer for character prediction
- It supports:
	- Forward propagation with loss computation
	- Autoregressive text generation from a given context

***

## **Training Pipeline**

### **Data Preparation**
- Raw text is converted into **integer-encoded characters**.
- A **vocabulary** is built directly from the dataset.
- The data is split into **training and validation sets**.

### **Batch Generation**
- Random contiguous character sequences are sampled.
- Targets are the same sequences shifted by one character.

### **Optimization**
- **Loss function:** Cross-entropy loss
- **Optimizer:** AdamW

Periodic evaluation monitors **overfitting and convergence**

***

## **Usage**

1. Place **tiny_shakespeare.txt** inside the `models/` directory
2. Run the **training script** to train the model
3. Execute **main.py** to generate text
4. **Pretrained weights** can be loaded to skip training

***

## **Sample Generated Text**

The model learns grammar, dialogue formatting, and stylistic structure despite operating only at the character level:

Et tu, Brute? O what is that sad?
And, King Richard, no longer peace and doth ever
Only bury king, this sits and writing,
As thus penceful to make offence and please.
Richard is the name? What sayestilence of due?
Farewell, that courtesy.

KING RICHARD II:
Except for you our purpose.

Second Citizen:
Once can be daily; prepare your fire to merry.

OXFORD:
Stops, go to them all you and hear it;
Nor fair of the thoughty and your affection
By your brother, for unpiection may go.

BUCKINGHAM:
You had scarce when Baptista's deserted:
For your honour mark, we'll pardon it;
For all servants all their flatterers coal-night,
Your lords are monister, as they dare.
Thus it could prove at Razaunt, then create
Do with much the effect him. Weeping, well eaten'd.
I hear, sir; you are up howly gone to Marcius:
Who see
Who call him he fix'd matcher; be not found
Save her labour in thy sort.

POMPEY:

Sirrah, sir;
Out of the men body members of those will move
I had called to have their purchasage
To meet hundred.'

First Murderer:
Ay, my lord;
And in my father deserves here I dain.

CAPULET:
And thus I was, to give her by the suit.
aid me, let me name had no wear: sooth:
Who call thy bend the household the clouds King Richard's blood,
Or shall pluck thou to't do again.
Not of the grave's prayer citizens,
To be fear it tell thee so, and deliver thee,
To quench him to his and loving to see:
Behold we laugh a tock to him or a purpose,
Who with these none hope hast done not know him,
But thou more approclaiment, do do undo a part,
To put the voice.

This demonstrates that **meaningful structure can emerge from purely character-based learning**.

***

## **Training Statistics (Excerpt)**

```
tiny_shakespeare.pt
step   200: train loss 2.4401, test loss 2.4653
step   400: train loss 2.0728, test loss 2.1762
step   600: train loss 1.6529, test loss 1.8009
step   800: train loss 1.4683, test loss 1.6798
step  1000: train loss 1.3641, test loss 1.5981
step  1200: train loss 1.2827, test loss 1.5401
step  1400: train loss 1.2247, test loss 1.5094
step  1600: train loss 1.1812, test loss 1.4891
step  1800: train loss 1.1368, test loss 1.4898
step  2000: train loss 1.1038, test loss 1.4972
```

Training loss steadily decreases, while validation loss stabilizes, indicating learned structure with limited semantic depth—expected for character-level models.

***

## **Future Improvements**

Possible extensions to eduGPT include:

- **Learning rate schedulers** (warmup, cosine decay)
- **Top-k and top-p sampling**
- **Temperature-controlled generation**
- **Word-level or BPE tokenization**
- **Mixed-precision (FP16) training**
- **Scaling to larger datasets and deeper models**

***

## **Conclusion**

eduGPT is **not intended to be a production-scale language model**. Its purpose is **clarity, transparency, and learning**.


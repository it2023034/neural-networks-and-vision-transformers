# Deep Learning Architectures: Backpropagation from Scratch, Attention & Vision Transformers

End-to-end implementations of foundational neural network mechanics in pure NumPy and transfer learning architectures in PyTorch, evaluating classical CNNs against Vision Transformers.

*Developed as part of the "Machine Learning" course at Harokopio University of Athens.*

## Repository Structure

### 1. [`01-mlp-backpropagation-from-scratch/`](./01-mlp-backpropagation-from-scratch)
* **Custom Neural Network Engine (NumPy):** Implemented a Multi-Layer Perceptron (MLP) from scratch without automatic differentiation, including forward pass, analytical backward propagation, Cross-Entropy loss, and Mini-Batch Stochastic Gradient Descent (SGD).
* **Activation & Optimization Analysis:** Benchmarked activation functions (`ReLU`, `Sigmoid`, `Tanh`), weight initialization schemes (Xavier/He), and learning rate schedules across multi-class classification tasks.
* **PyTorch Verification:** Validated analytical gradients and convergence behavior against an identical architecture implemented in PyTorch (`torch.nn` & `autograd`).

### 2. [`02-transformers-attention-and-vit/`](./02-transformers-attention-and-vit)
* **Scaled Dot-Product Attention & Transformer Encoder (NumPy):** Implemented the attention mechanism $\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$, causal masking, and a complete Transformer Encoder block (Multi-Head Self-Attention, Residual Connections, LayerNorm, FFN) from scratch.
* **CNN vs. Vision Transformer Benchmark (PyTorch):** Fine-tuned pretrained **ResNet-50** and **ViT-B/16** models on the **Oxford-IIIT Pet Dataset** (37 classes), comparing feature extraction (frozen backbone) vs. full end-to-end fine-tuning.
* **Evaluation & Interpretability:** Analyzed validation accuracy, convergence speed, confusion matrices, and attention/feature representations across architectures.

## Tech Stack
* **Language:** Python 3
* **Libraries:** PyTorch, Torchvision, NumPy, Scikit-learn, Matplotlib

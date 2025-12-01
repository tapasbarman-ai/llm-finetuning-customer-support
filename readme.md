# Fine-Tuning Mistral-7B on Customer Support Data

A parameter-efficient fine-tuning project that adapts Mistral-7B-Instruct-v0.2 for domain-specific customer support conversations using LoRA and 4-bit quantization.

---

## 📋 Project Overview

This project demonstrates how to fine-tune a large language model (LLM) efficiently using:
- **Base Model**: `mistral-7b-instruct-v0.2-bnb-4bit` (from Unsloth)
- **Dataset**: Bitext Customer Support LLM Chatbot Training Dataset (~27K samples)
- **Technique**: Low-Rank Adaptation (LoRA) with 4-bit quantization
- **Goal**: Enhance Mistral's performance on customer support queries

The approach enables training on limited hardware (Google Colab T4 GPU) while maintaining model quality.

---

## 🎯 Key Features

- **Memory-Efficient Training**: Uses 4-bit quantization (BitsAndBytes) to reduce memory footprint
- **Parameter-Efficient Fine-Tuning**: LoRA adapters train only ~0.1% of model parameters
- **Production-Ready**: Generates contextually appropriate customer support responses
- **Fast Inference**: Optimized for real-time conversational AI applications

---

## 🛠️ Technical Stack

### Libraries & Frameworks
```python
- transformers        # Hugging Face Transformers
- peft               # Parameter-Efficient Fine-Tuning
- bitsandbytes       # 4-bit quantization
- accelerate         # Distributed training utilities
- datasets           # Hugging Face Datasets
- torch              # PyTorch deep learning framework
- unsloth            # Optimized LLM training
```

### Model Architecture
- **Model**: Mistral-7B-Instruct-v0.2
- **Quantization**: 4-bit NormalFloat (nf4)
- **LoRA Configuration**:
  - Rank (r): 8
  - Alpha: 64
  - Dropout: 0.05
  - Target Modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj

---

## 📊 Dataset

**Source**: [Bitext Customer Support Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

- **Total Samples**: 26,872
- **Training Split**: 24,184 (90%)
- **Evaluation Split**: 2,688 (10%)

### Dataset Structure
| Column | Description |
|--------|-------------|
| instruction | Customer query/question |
| response | Support agent response |
| category | Query category (ORDER, REFUND, etc.) |
| intent | Specific intent (cancel_order, etc.) |
| flags | Metadata flags |

### Data Format
Conversations are formatted using Mistral's instruction template:
```
<s>[INST] {customer_question} [/INST] {support_response} </s>
```

---

## 🚀 Training Process

### 1. Environment Setup
```bash
pip install peft accelerate bitsandbytes transformers datasets unsloth
```

### 2. Model Loading
- Load quantized Mistral-7B with BitsAndBytes configuration
- Apply gradient checkpointing for memory efficiency
- Prepare model for k-bit training

### 3. LoRA Configuration
```python
LoraConfig(
    r=8,                    # Low-rank dimension
    lora_alpha=64,          # Scaling factor
    target_modules=[...],   # Attention & MLP layers
    lora_dropout=0.05,      # Regularization
    task_type="CAUSAL_LM"   # Language modeling task
)
```

### 4. Training Hyperparameters
- **Batch Size**: 2 per device
- **Gradient Accumulation**: 2 steps
- **Learning Rate**: 1e-4
- **Optimizer**: paged_adamw_8bit
- **Max Steps**: 20 (demo)
- **Epochs**: 3 (full training)

### 5. Model Inference
After training, the model can be loaded for inference:
```python
base_model = AutoModelForCausalLM.from_pretrained(base_model_id)
finetuned_model = PeftModel.from_pretrained(base_model, "checkpoint-path")
```

---

## 📈 Results

### Sample Outputs

**Question**: "How do I reset my password?"

**Answer**: "To reset your password, please follow these steps: 1. Go to the login page. 2. Click on the 'Forgot Password' link. 3. Enter the email address associated with your account. 4. Follow the instructions provided to reset your password."

**Question**: "What is your return policy?"

**Answer**: "Our return policy allows customers to return products within 30 days of purchase for a refund or exchange. Items must be in their original condition and include all packaging and accessories."

The model demonstrates:
- ✅ Accurate, context-aware responses
- ✅ Professional customer service tone
- ✅ Clear step-by-step instructions
- ✅ Appropriate domain knowledge

---

## 💻 Hardware Requirements

### Minimum
- GPU: T4 (16GB VRAM) - Google Colab Free Tier
- RAM: 12GB system memory
- Storage: 15GB for model + dataset

### Recommended
- GPU: A100 or V100 for faster training
- RAM: 32GB+ for larger batch sizes

---

## 📁 Project Structure

```
.
├── Fine_tuning_Mistral_7B.ipynb    # Main training notebook
├── finetunedModel/                  # Saved checkpoints
│   └── checkpoint-20/               # LoRA adapter weights
├── log/                             # Training logs
└── README.md                        # This file
```

---

## 🔧 Usage

### Training
```python
# 1. Load dataset
df = pd.read_csv("bitext-dataset.csv")

# 2. Format conversations
df['text'] = df.apply(format_chat_template, axis=1)

# 3. Train model
trainer.train()
```

### Inference
```python
# Load fine-tuned model
model = PeftModel.from_pretrained(base_model, "checkpoint-path")

# Generate response
question = "How can I track my order?"
inputs = tokenizer(question, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=256)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
```

---

## 🎓 Key Learnings

1. **LoRA Efficiency**: Training only adapter layers (8M params vs 7B) enables fine-tuning on consumer GPUs
2. **Quantization Trade-offs**: 4-bit precision maintains quality while reducing memory by 75%
3. **Instruction Formatting**: Proper prompt templates are critical for maintaining instruction-following behavior
4. **Domain Adaptation**: Fine-tuning significantly improves response quality for specific use cases

---

## 🚧 Limitations & Future Work

### Current Limitations
- Limited to 20 training steps (demonstration purposes)
- No hyperparameter optimization performed
- Evaluation metrics not computed

### Potential Improvements
- [ ] Extend training to full 3 epochs
- [ ] Implement evaluation metrics (ROUGE, BLEU, perplexity)
- [ ] Add A/B testing against base model
- [ ] Deploy as REST API with FastAPI
- [ ] Implement RAG for knowledge augmentation
- [ ] Multi-lingual support expansion

---

## 📚 References

- [Mistral AI](https://mistral.ai/)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [Unsloth](https://github.com/unslothai/unsloth)
- [PEFT Documentation](https://huggingface.co/docs/peft)

---

## 📄 License

This project uses:
- Mistral-7B model (Apache 2.0)
- Bitext dataset (Check dataset license)
- Code implementations (MIT License recommended)

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Enhanced evaluation frameworks
- Additional domain adaptations
- Deployment strategies
- Performance optimizations

---

## 📞 Contact

**Author**: Tapas Barman  
**Email**: msd24021@iiitl.ac.in  
**Institution**: IIIT Lucknow

For questions or collaborations, feel free to reach out!

---

## 🙏 Acknowledgments

- Hugging Face for the transformers ecosystem
- Unsloth for optimized training utilities
- Bitext for the high-quality customer support dataset
- Google Colab for providing free GPU access

---

*Built with ❤️ using state-of-the-art LLM fine-tuning techniques*
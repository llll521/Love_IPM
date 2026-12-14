
## LLMs grading

Generative auto-scoring typically pairs lengthy prompts with brief numerical targets, resulting in only a very small proportion of token positions receiving direct supervision during standard fine-tuning. Meanwhile, existing prompt-based supervision strategies often rely on manually selected loss weights, which may vary across different tasks. To address these limitations, we propose “Target-Anchored Dynamic Supervision” (TADS), a training objective that samples a shared supervision boundary for each local mini-batch and computes a causal language modeling loss for the generated continuous suffixes while preserving the full scoring objective. This design introduces diverse token-level supervision granularity without adding extra parameters. Additionally, we release Chinese-QA, a Chinese automatic question-answering scoring dataset containing 10,668 answers to 425 questions (from second-language learners), along with expert-annotated scores ranging from 0 to 8. We evaluated TADS using various open-source large language models (LLMs) across three automatic scoring benchmark datasets in three languages. Experimental results demonstrate that TADS consistently delivers outstanding performance across different datasets and model scales. Furthermore, the dataset we release will help advance research on LLM-based automatic scoring.





## Project Structure.
```plaintext
.
├── argument_utils.py       # Command-line argument configuration
├── config.yaml             # DeepSpeed configuration file
├── Datasets_utils                    # Data-related modules
│   ├── __init__.py
│   ├── data_utils.py       # Data processing utilities
│   └── qa_dataset.py       # QA dataset processing
├── Datasets                    # Experiment Datasets
│   ├──Public Datasets
│       ├── Mohler Datasets
│       ├── AES-ENEM Datasets    
│   ├──Ours Datasets
│       ├── Chinese-QA Datasets     
├── train_utils.py          # Training helper functions
├── train.py                # Main training script
├── trainer.py              # Trainer class
├── inference.py            # Inference script
├── merge_lora.py           # LoRA weight merging script
├── finetune.sh             # Training script
├── vllm.sh                 # vLLM inference script
└── m_lora.sh               # Model merging script
```
### Main Dependencies
- Python 3.12+
- PyTorch 2.6+
- Transformers 4.30+
- DeepSpeed
- vLLM (for inference)
- PEFT (for LoRA fine-tuning)
- Accelerate
- Batch_size : 24
- Epoch_num : 8 
- Learning_rate : 3e-04
- seed : 3407
- Lora_rank : 64 
- Lora_alpha  : 16 
- Lora_dropout : 0.05 
- Temperature  : 0 
- Top_k  : 1 
- Top_p  : 1 

### Install Dependencies

pip install torch transformers datasets peft deepspeed accelerate vllm

#### 1. Data Preparation
   
Training and evaluation data should be in JSON format, containing the following fields:

json
{
  “question”: “Computer-related question”,
  “answer”: “Answer to be scored”,
  “human_score”: Human-assigned score
}

#### 2. Train Model
   
Modify path configurations in finetune.sh

bash finetune.sh

#### 3. Inference Testing

Perform efficient inference using vLLM

bash vllm.sh

#### 4. Merge LoRA Weights

Merge LoRA weights into the base model

bash m_lora.sh

Detailed Configuration

Training Parameters (argument_utils.py)

--train_data: Training data path

--eval_data: Evaluation data path

--output_dir: Output directory

--pre_trained_model: Pre-trained model path

--train_batch_size: Total training batch size

--per_device_batch_size: Batch size per device

--max_length: Maximum sequence length

--num_train_epochs: Number of training epochs

--lora: Whether to use LoRA fine-tuning

--lr: Learning rate

--gradient_checkpointing: Enable gradient checkpointing

DeepSpeed Configuration (config.yaml)
Project uses DeepSpeed ZeRO-3 for distributed training:

Mixed precision: bfloat16

Gradient accumulation steps: 6

ZeRO stages: 3

Number of processes: 2

Training workflow
Data preprocessing
Read JSON-formatted QA data

Build prompt template

Encode using tokenizer

Create cached dataset to accelerate training

Model training
Load pretrained model

Configure LoRA (if enabled)

Distributed training with DeepSpeed

Periodically save checkpoints

Loss Calculation
During training: Randomly mask parts of the prompt, compute full loss
During validation: Compute loss only for the scoring portion

Inference Process
Inference using vLLM
Load model and tokenizer

Build batch inference prompt

Generate results using vLLM's efficient inference engine

Save inference results


## License

The source code in this repository is released under the MIT License.
See the `LICENSE` file for details.


#### Note: The code we present is an example based on experiments conducted with Llama-3.1-8B-Instruct on the Chinese-QA dataset. The model foundation and dataset should be modified according to actual running conditions.



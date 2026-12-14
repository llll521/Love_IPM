import json
from vllm import LLM
import torch
import os
import argparse

os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
# os.environ["VLLM_LOG_LEVEL"] = "ERROR"
# os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"


def argument():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str,
                        default=r"")
    parser.add_argument("--output_file", type=str, default=r"")
    parser.add_argument("--data_file", type=str, default=r"")

    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--bsz", type=int, default=32)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.6)
    parser.add_argument("--trust_remote_code", type=bool, default=True)
    parser.add_argument("--mixed_precision", type=str, choices=["no", "fp16", "bf16", ], default="bf16")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--top_p", type=float, default=1)
    parser.add_argument("--qas_type", type=str, default="mul")
    args = parser.parse_args()
    return args

def load_model(args):
    if args.mixed_precision == "bf16":
        dtype = torch.bfloat16
    elif args.mixed_precision == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32
    # Initialize the vLLM inference engine.
    llm = LLM(model=args.model_dir,  #Path to the pretrained or fine-tuned model.
              tensor_parallel_size=args.rank,  #Number of GPUs used for tensor parallel inference.
              trust_remote_code=args.trust_remote_code,
              dtype=dtype,  #dtype
              max_model_len=args.max_length,  #max_length
              seed=args.seed,
              gpu_memory_utilization=args.gpu_memory_utilization  #Fraction of GPU memory that can be allocated by vLLM.
              )
    # Obtain and update the default generation parameters.
    sampling_params = llm.get_default_sampling_params()
    sampling_params.temperature = args.temperature  #
    sampling_params.top_p = args.top_p  #Nucleus sampling probability threshold.
    sampling_params.top_k = args.top_k  #Restrict token sampling to the top-k candidates.
    sampling_params.max_tokens = args.max_length  #
    return llm, sampling_params

def read_file(file_path):
    """
      Read a JSONL dataset.

      Each line in the input file must contain one valid JSON object.

      Args:
          file_path: Path to the JSONL input file.

      Returns:
          list: Parsed dataset samples.
      """
    datasets = []
    with open(file_path, 'r', encoding='utf-8') as r:
        for line in r.readlines():
            data = json.loads(line)
            datasets.append(data)
    return datasets

def get_example(examples):
    example_list = examples.get("example", None)

    if example_list is None:
        return None
    else:
        example_str = "Scoring Example:\n"
        for i, k in enumerate(example_list):
            example_str += f"  example{i+1}:\n    answer：{k[0]}\n   final score：{k[1]}\n"
    return example_str

#prompt
def apply_prompt(self, example):
    question = example["question"]
    answer = example["answer"]
    score = example["human_score"]

    prompt = "<|begin_of_text|>"
    prompt += "<|start_header_id|>"
    prompt += "user\nTask description: You are a professional computer teacher. You will assign a reasonable score to answers regarding computer-related questions, with the score not exceeding 5 points.<|eot_id|>\n"

    prompt += f"question：{question}\n"
    # ex_str = self.get_example(example)
    # if ex_str is not None:
    #     prompt += ex_str
    prompt += f"Pending rating response：{answer}\n"
    prompt += "Directly provide the final score. The output format is: \nFinal score: Score<|end_header_id|>\n"

    prompt += "<|start_header_id|>assistant\n"
    prompt += f"Final score: "

    return prompt

def main(args):

    mdoel, sp = load_model(args)
    ds = read_file(args.data_file)
    prompts = []
    for qa in ds:
        prompt = apply_prompt(qa)
        prompts.append(prompt)
    num_prompt = len(prompts)
    bsz = args.bsz
    n = num_prompt // bsz

    # Process prompts in batches. This iteration strategy avoids creating
    # an empty final batch when the dataset size is divisible by batch size.

    with open(args.output_file, "w", encoding="utf-8") as w:
        for i in range(n+1):
            if (i + 1) * bsz < num_prompt:
                sub_prompt = prompts[i * bsz:(i + 1) * bsz]
            else:
                sub_prompt = prompts[i * bsz:]
            outputs = mdoel.generate(sub_prompt, sp)
            for j, output in enumerate(outputs):
                generated_text = output.outputs[0].text
                pt = output.prompt
                write_text = {
                    "question": ds[i * bsz + j]["question"],
                    "answer": ds[i * bsz + j]["answer"],
                    "human": ds[i * bsz + j]["human_score"],
                    "llm": generated_text
                }
                w.write(json.dumps(write_text, ensure_ascii=False))
                w.write("\n")

if __name__ == '__main__':
    args = argument()
    main(args)


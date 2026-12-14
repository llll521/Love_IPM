import argparse
import functools
import os

from transformers import AutoConfig, AutoProcessor, AutoModelForCausalLM
from peft import PeftModel, PeftConfig

parser = argparse.ArgumentParser()
parser.add_argument("--lora_model", type=str, default="", help="Path for saved fine-tuned models")
parser.add_argument('--output_dir', type=str, default='',    help="Merged Model Save Directory")
parser.add_argument("--local_files_only", type=bool, default=False, help="Should the model only be loaded locally without attempting to download?")
args = parser.parse_args()
print(args)
#  Validate the LoRA adapter directory
assert os.path.exists(args.lora_model), f"Model file{args.lora_model}Does not exist"

peft_config = PeftConfig.from_pretrained(args.lora_model)

#  Load the base model
device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
base_model = AutoModelForCausalLM.from_pretrained(peft_config.base_model_name_or_path, device_map={"": "cpu"},
                                                             local_files_only=args.local_files_only)


model = PeftModel.from_pretrained(base_model, args.lora_model, local_files_only=args.local_files_only)
#  Load the corresponding processor
tokenizer = AutoProcessor.from_pretrained(peft_config.base_model_name_or_path,
                                                            local_files_only=args.local_files_only)

model = model.merge_and_unload()
model.train(False)
# Construct the output directory
if peft_config.base_model_name_or_path.endswith("/"):
    peft_config.base_model_name_or_path = peft_config.base_model_name_or_path[:-1]
save_directory = os.path.join(args.output_dir, f'{os.path.basename(peft_config.base_model_name_or_path)}-finetune')
os.makedirs(save_directory, exist_ok=True)

model.save_pretrained(save_directory, state_dict=model.state_dict(), max_shard_size='4GB')
tokenizer.save_pretrained(save_directory)
print(f'The merged model remains at：{save_directory}')

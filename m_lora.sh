export CUDA_VISIBLE_DEVICES="6,7"


model_name=''
step_num=''
lora_model=''
output_dir=''
python merge_lora.py  \
    --lora_model  $lora_model \
    --output_dir  $output_dir
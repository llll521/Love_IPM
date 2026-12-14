export VLLM_LOG_LEVEL=ERROR
export VLLM_LOGGING_LEVEL=ERROR

model_name=
step_num=
model_dir=
result_name=
datasets_dir=
datasets_name=  #test.json  #
CUDA_VISIBLE_DEVICES=6,7 python inference.py --model_dir $model_dir  --output_file $result_name  --data_file $datasets_dir/$datasets_name \
                         --rank 2 --gpu_memory_utilization 0.9  --bsz 256

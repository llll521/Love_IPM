import os
from datasets import load_dataset

#Dateset
class QARawDateset(object):

    def __init__(self, args):
        self.raw_datasets = load_dataset(
            'json',
            data_files={
                "train" : args.train_data,
                "eval" : args.eval_data,
            })

    def get_train_dataset(self):
        return self.raw_datasets["train"]

    def get_eval_dataset(self):
        return self.raw_datasets["eval"]

    def get_example(self, examples):
        example_list = examples.get("example", None)

        if example_list is None:
            return None
        else:
            example_str = "Scoring Example:\n"
            for i, k in enumerate(example_list):
                example_str += f"  example{i + 1}:\n    answer：{k[0]}\n   final score：{k[1]}\n"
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
        prompt += f"Final score: {score}<|end_header_id|>"

        return prompt

if __name__ == '__main__':
    data_path = r""
    QARawDateset(seed=34, local_rank=-1, dataset_name=data_path)
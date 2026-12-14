import os
import math
import torch
import logging
import random
from Datasets import data_utils
from torch.optim import AdamW
from train_utils import to_device
from torch.utils.data import RandomSampler
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from transformers import (
    default_data_collator,
    get_scheduler,
)

# Helper function for distributed training: averages a tensor across all processes.

def get_all_reduce_mean(tensor):
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    tensor = tensor / torch.distributed.get_world_size()
    return tensor
# The token id used to ignore certain positions in the loss computation (default pad token id).
ignore_index = 151643
class Trainer:
    def __init__(
            self,
            args,
            rank,
            model,
            optimizer=None,
            scheduler=None,
            train_data=None,
            eval_data=None,
            processor=None,
            accelerator=None
    ):
        self.args = args
        self.rank = rank
        self.model=model
        self.processor = processor
        self.accelerator = accelerator
        self.loss_func = torch.nn.CrossEntropyLoss()
        self.batch_size = args.train_batch_size

        self.steps = 0
        self.log_interval = args.log_interval
        self.save_interval = args.save_interval
        self.device = accelerator.device
        self.loss_function = model.loss_function
        self.vocab_size = model.config.vocab_size
        if train_data is None:
            self.train_data, self.eval_data = self.build_dataset()

        if args.train_batch_size > args.per_device_batch_size:
            self.gradient_accumulation_steps = args.train_batch_size // args.per_device_batch_size

        if optimizer is None:
            optimizer = AdamW(params=self.model.parameters(), lr=self.args.lr, betas=(0.9, 0.95), fused=True)
        if scheduler is None:
            scheduler = self.build_scheduler(optimizer)

        self.warp_model_optim_scheduler(model, optimizer, scheduler)

    def build_dataset(self):
        """Create training and evaluation DataLoaders."""
        train_dataset, eval_dataset = data_utils.create_dataset(
            args=self.args, tokenizer=self.processor)

        train_sampler = RandomSampler(train_dataset)
        eval_sampler = RandomSampler(eval_dataset)
        train_dataloader = DataLoader(train_dataset,
                                      collate_fn=default_data_collator,
                                      sampler=train_sampler,
                                      batch_size=self.args.per_device_batch_size)

        eval_dataloader = DataLoader(eval_dataset,
                                     collate_fn=default_data_collator,
                                     sampler=eval_sampler,
                                     batch_size=self.args.per_device_batch_size)
        return train_dataloader, eval_dataloader

    def build_scheduler(self, optimizer):
        """Create a learning rate scheduler based on training steps."""
        num_update_steps_per_epoch = math.ceil(
            len(self.train_data) / self.gradient_accumulation_steps)
        lr_scheduler = get_scheduler(
            name=self.args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=self.args.num_warmup_steps,
            num_training_steps=self.args.num_train_epochs * num_update_steps_per_epoch,
        )
        return lr_scheduler

    def save_checkpoint(
        self,
        epoch,
        step=None
    ):
        # Create the checkpoint directory when necessary.
        os.makedirs(self.args.output_dir, exist_ok=True)
        if step is not None:
            ckpt_name = f"model.pt.step{self.steps}"
        else:
            ckpt_name = f"model.pt.ep{epoch}"
        filename = os.path.join(self.args.output_dir, ckpt_name)
        if self.accelerator.is_main_process:
            logging.info(f"Save checkpoint: {epoch+1}, step: {step}, total_step: {self.steps} to {filename}\n")
            # Switch the model to evaluation mode before serialization.
        self.model.eval()
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.save_pretrained(
            save_directory=filename,
            is_main_process=True,
            state_dict=self.accelerator.get_state_dict(self.model)
        )
        # Release unused cached GPU memory.
        torch.cuda.empty_cache()

    def train(self):
        for epoch in range(self.args.num_train_epochs):
            if self.accelerator.is_main_process:
                logging.info(f"start training epoch: {epoch+1} / {self.args.num_train_epochs}")
            self.train_epoch(epoch)
            # Validation and checkpointing after each epoch.
            losses = self.validate_epoch(epoch=epoch)
            self.save_checkpoint(epoch, step=self.steps,)

    def train_epoch(self, epoch):
        """
               Train the model for one epoch.

               Args:
                   epoch: Index of the current epoch.
               """
        for batch_idx, batch in enumerate(self.train_data):
            self.model.train()
            self.steps += 1
            batch = to_device(batch, self.device)
            loss = self.forward_step(batch, is_training=True)
            self.backward_step(loss, batch_idx+1)
            if self.steps % (self.log_interval*self.gradient_accumulation_steps) == 0:
                self.log(self.steps, loss, epoch, tag="train")
            if self.steps % (self.save_interval*self.gradient_accumulation_steps) == 0:
                losses = self.validate_epoch(epoch=epoch)
                self.save_checkpoint(epoch, step=self.steps,)


    def train_labels(self, input_ids, labels):
       #   Token ID associated with the marker near the target output.
        end_index = 78191
        #start_index = 872
       # Token ID associated with the selected prompt start marker.
        start_index =882
        batch_indices, end_mask_indices = torch.where(input_ids == end_index)
        _, start_mask_indices = torch.where(input_ids == start_index)

        if start_mask_indices.numel() == 0 or end_mask_indices.numel() == 0:
  
            print("Warning: Could not find start or end token in the batch. Skipping masking.")
            return labels
        end_mask_indices += 5
        max_idx = start_mask_indices.max()
        min_idx = end_mask_indices.min()
        need_mask_indices = random.randint(max_idx, min_idx)
        labels[:, :need_mask_indices] = ignore_index
        return labels

    def eval_labels(self, input_ids, labels):
        #end_index = 77091
        end_index = 78191
        # Locate target markers.
        batch_indices, end_mask_indices = torch.where(input_ids == end_index)
        end_mask_indices += 5
        min_idx = end_mask_indices.min()
        labels[:, :min_idx] = ignore_index
        return labels

    def forward_step(self, batch, is_training=True):
        retval = self.model(**batch, ignore_index=151643)
        logits = retval["logits"]
        input_ids = batch["input_ids"]

        labels = input_ids.clone()
        if is_training == True:  #The training and validation loss calculations differ. During training, the loss includes both the loss from randomly masking the prompt and the score loss. Validation only calculates the score loss.
            labels = self.train_labels(input_ids, labels)
        else:
            labels = self.eval_labels(input_ids, labels)
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, ignore_index=151643)
        return loss

    def backward_step(self, loss, batch_idx):
        """
               Backpropagate the loss and perform an optimizer update.

               Args:
                   loss: Scalar training loss.
                   batch_idx: One-based micro-batch index within the current epoch.
               """
        self.accelerator.backward(loss)
        self.accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
        if batch_idx % self.gradient_accumulation_steps == 0:
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

    def validate_epoch(
        self,
        epoch
    ):
        if self.accelerator.is_main_process:
            logging.info(f"start evauating epoch: {epoch+1} / {self.args.num_train_epochs}")
        self.model.eval()
        losses = 0
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.eval_data):
                batch = to_device(batch, self.device)
                loss = self.forward_step(batch, is_training=False)
                losses += loss.cpu().float()
            losses = losses / (batch_idx + 1)
            try:
                losses = get_all_reduce_mean(losses)
            except:
                pass
            if self.accelerator.is_main_process:
                self.log(self.steps, losses, epoch, tag="eval")
        return losses

    def log(
        self,
        step,
        loss,
        epoch,
        tag="train",
    ):
        """
                Write a formatted training or validation message to the logger.

                Args:
                    step: Current global training step.
                    loss: Current loss value.
                    epoch: Current epoch index.
                    tag: Log category, such as `train` or `eval`.
                """
        loss = loss.float()
        description = (
            f"{tag}, "
            f"step: {step}, "
            f"epoch: {epoch}/{self.args.num_train_epochs}, "
            f"loss: {loss}, "
            f"rank: {self.rank}"
        )
        logging.info(description)

    def warp_model_optim_scheduler(self, model, optime, scheduler):
        """
                Prepare training components through the accelerator.

                Args:
                    model: Model to be wrapped for distributed execution.
                    optime: Optimizer to be prepared.
                    scheduler: Learning-rate scheduler to be prepared.
                """
        self.model, self.train_data, self.eval_data, self.optimizer, self.scheduler = self.accelerator.prepare(
            model,
            self.train_data,
            self.eval_data,
            optime,
            scheduler
        )


import torch
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class DistValLossHook(Hook):
    """Distributed hook that logs validation loss without IoU evaluation."""

    def __init__(self, dataloader, interval=1, by_epoch=True, start=None):
        self.dataloader = dataloader
        self.interval = interval
        self.by_epoch = by_epoch
        self.start = start

    def _should_evaluate(self, runner):
        if self.start is not None:
            if self.by_epoch and runner.epoch < self.start:
                return False
            if not self.by_epoch and runner.iter < self.start:
                return False
        if self.by_epoch:
            return self.every_n_epochs(runner, self.interval)
        return self.every_n_iters(runner, self.interval)

    def after_train_epoch(self, runner):
        if self.by_epoch and self._should_evaluate(runner):
            self._compute_val_loss(runner)

    @torch.no_grad()
    def _compute_val_loss(self, runner):
        model = runner.model
        was_training = model.training
        model.train()

        runner.logger.info("Computing validation loss...")
        runner.log_buffer.clear()
        for data_batch in self.dataloader:
            outputs = model.val_step(data_batch, runner.optimizer)
            log_vars = {
                f"val/{key}": value for key, value in outputs["log_vars"].items()
            }
            runner.log_buffer.update(log_vars, outputs["num_samples"])

        model.train(was_training)

        runner.log_buffer.average()
        runner.log_buffer.output["eval_iter_num"] = len(self.dataloader)
        runner.log_buffer.ready = True

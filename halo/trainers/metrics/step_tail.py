"""A step's metric collectives and host reads, launched as its optimizer update starts: the update writes nothing they
read, so on a side stream behind the gradient clip they run beside it, and the step's end and its log read host numbers
where each was due (``HALO_STEP_TAIL_READS``)."""

from __future__ import annotations

import weakref
from typing import ClassVar, NamedTuple

import torch
from transformers import TrainerState
from transformers.trainer_callback import DefaultFlowCallback
from transformers.trainer_pt_utils import nested_gather
from transformers.trainer_utils import IntervalStrategy

from halo.env import env_flag
from halo.kernels.pinned_staging import PendingRead

# The step work a callback drains at the step's end and a logged step's loss gather, loss metrics and token counts,
# launched behind the clip during the update and read where each was due (on); 0 runs each where it is read.
STEP_TAIL_READS = env_flag("HALO_STEP_TAIL_READS", True)


class _StepTail(NamedTuple):
    """Optimizer step ``step``'s world loss gather, transformers' ``nested_gather(tr_loss).mean()``, in flight; the
    train state, which each ``train()`` builds afresh, keeps an interrupted run's from a later run's step."""

    state: TrainerState
    step: int
    loss: PendingRead


class StepTailReadsMixin:
    # Opted in by a trainer on transformers' own loop whose log drains its metrics through the reads below.
    READS_STEP_TAIL_AHEAD: ClassVar[bool] = False
    _step_tail: _StepTail | None = None
    # Recorded as the optimizer step starts, behind the clip and the skip verdict's loss restore.
    _update_start: torch.cuda.Event | None = None
    _tail_stream: torch.cuda.Stream | None = None

    def _install_step_tail_reads(self) -> None:
        """Once per optimizer: its step's start marks the update, and its step's end, with the update queued, launches
        the reads. A step the host skips runs neither, so its step end and log read as they would without."""
        optimizer = getattr(self.optimizer, "optimizer", self.optimizer)
        # fp16's loss scaler skips the step on a rank whose own gradients overflowed, which would leave a peer's
        # reads in a collective alone.
        if not (STEP_TAIL_READS and self.READS_STEP_TAIL_AHEAD) or self.args.fp16:
            return
        if getattr(optimizer, "_step_tail_reads", False):
            return
        trainer_ref = weakref.ref(self)

        def mark(_optimizer, _args, _kwargs) -> None:
            trainer = trainer_ref()
            if trainer is not None:
                trainer._mark_update_start()

        def read(_optimizer, _args, _kwargs) -> None:
            trainer = trainer_ref()
            if trainer is not None:
                trainer._read_step_tail()

        optimizer.register_step_pre_hook(mark)
        optimizer.register_step_post_hook(read)
        optimizer._step_tail_reads = True

    def _mark_update_start(self) -> None:
        tr_loss = getattr(self, "_tr_loss", None)
        if getattr(self, "_materializing_optimizer_state", False) or tr_loss is None or not tr_loss.is_cuda:
            return
        if self._update_start is None:
            self._update_start = torch.cuda.Event()
        self._update_start.record(torch.cuda.current_stream(tr_loss.device))

    def _read_step_tail(self) -> None:
        """COLLECTIVE. On a side stream that waits for the update's start: what a callback does at the step's end that
        offers it (``read_step_end_ahead``), the step work a callback drains there and, on a step that logs, its log's
        loss gather and reductions, in the order the step's end and log ask for them."""
        tr_loss = getattr(self, "_tr_loss", None)
        if getattr(self, "_materializing_optimizer_state", False) or tr_loss is None:
            return
        step = self.state.global_step + 1
        logs = self._logs_at_step_end(step)
        drains_work = self._step_work_source_bound and self.args.include_num_input_tokens_seen == "all"
        # Duck-typed, as the trainer package imports nothing from the callbacks.
        step_end_reads = [cb for cb in self.callback_handler.callbacks if hasattr(cb, "read_step_end_ahead")]
        if not (logs or drains_work or step_end_reads):
            return
        stream = None
        if tr_loss.is_cuda:
            if self._tail_stream is None:
                # High priority, so its few blocks are scheduled ahead of the update's queued ones.
                self._tail_stream = torch.cuda.Stream(tr_loss.device, priority=-1)
            stream = self._tail_stream
            if self._update_start is not None:
                stream.wait_event(self._update_start)
            else:
                stream.wait_stream(torch.cuda.current_stream(tr_loss.device))
        with torch.cuda.stream(stream):
            for callback in step_end_reads:
                callback.read_step_end_ahead(self.model, self.state)
            if drains_work:
                self.read_step_work_ahead()
            if logs:
                loss = PendingRead(nested_gather(tr_loss, self.args.parallel_mode).mean())
                self._step_tail = _StepTail(self.state, step, loss)
                self._read_log_metrics_ahead()

    def _logs_at_step_end(self, step: int) -> bool:
        """Whether transformers' flow callback asks for a log at ``step``'s end, the one place a train step logs."""
        args = self.args
        if args.logging_strategy != IntervalStrategy.STEPS:
            return False
        if not any(isinstance(callback, DefaultFlowCallback) for callback in self.callback_handler.callbacks):
            return False
        return (step == 1 and args.logging_first_step) or step % self.state.logging_steps == 0

    def _read_log_metrics_ahead(self) -> None:
        """COLLECTIVE. The reductions the step's log drains, launched on the current stream: the token counts. A trainer
        launches its own loss metrics ahead of them, as its log drains them first."""
        self.read_token_counts_ahead()

    def _finish_step_tail(self, tr_loss, *args, **kwargs) -> None:
        """At a step's log, save and evaluate pass, over ``transformers.Trainer._maybe_log_save_evaluate``'s arguments:
        the log of a step whose loss gather ran during its update, whose ``on_log`` clears ``should_log`` so the base
        logs nothing more. A step that does not log counts its token counts here."""
        tail, self._step_tail = self._step_tail, None
        if tail is None or tail.state is not self.state or tail.step != self.state.global_step:
            return
        if self.control.should_log and self.state.global_step > self._globalstep_last_logged:
            self._log_step_tail(tail, tr_loss, *args, **kwargs)
        elif self._token_counts_ahead is not None:
            self._drain_token_counts()

    def _logged_grad_norm(self, grad_norm):
        """The step's pre-clip norm as a host number. The non-finite guard's pinned copy of it lands behind the clip, so
        reading that waits for the clip alone, where ``grad_norm.item()`` would also drain the queued update."""
        if not isinstance(grad_norm, torch.Tensor):
            return grad_norm
        unread = getattr(self, "_unread_verdict", None)
        copied = getattr(self, "_verdict_copied", None)
        if unread is not None and unread[0] == self.state.global_step and copied is not None:
            copied.synchronize()
            return self._verdict_norm.item()
        return grad_norm.item()

    def _log_step_tail(
        self,
        tail: _StepTail,
        tr_loss,
        grad_norm,
        model,
        trial,
        epoch,
        ignore_keys_for_eval,
        start_time,
        learning_rate=None,
    ) -> None:
        """transformers' train log, over the loss mean ``tail`` gathered."""
        loss = tail.loss.read()
        tr_loss -= tr_loss
        logs = {"loss": loss / (self.state.global_step - self._globalstep_last_logged)}
        if grad_norm is not None:
            logs["grad_norm"] = self._logged_grad_norm(grad_norm)
        logs["learning_rate"] = self._get_learning_rate() if learning_rate is None else learning_rate
        self._total_loss_scalar += loss
        self._globalstep_last_logged = self.state.global_step
        self.store_flos()
        self.log(logs, start_time)

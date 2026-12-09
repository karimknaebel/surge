"""Run the training data pipeline in a spawned CPU process."""

import random
import traceback
from queue import Empty

import torch.multiprocessing as mp

from .dataloader import TrainDataLoaderPipeline


def _produce(config, batch_size, buffer_size, seed, connection, slots):
    def send(message):
        try:
            connection.send(message)
        except BrokenPipeError:
            if not connection.poll():
                raise
            return False
        return True

    try:
        with TrainDataLoaderPipeline(config, batch_size, buffer_size=buffer_size, seed=seed) as pipeline:
            # The trainer never sends data; readability means it closed its end.
            while not connection.poll():
                if not slots.acquire(timeout=5):
                    continue
                try:
                    batch = pipeline.get(timeout=5)
                except Empty:
                    slots.release()
                    continue
                if not send(("batch", batch)):
                    break
    except Exception:  # noqa: BLE001 - propagate child failures with their traceback to the parent
        send(("error", traceback.format_exc()))
        # Keep shared tensor storage available for any preceding batches until
        # the trainer has received the error and closed the loader.
        connection.poll(None)


class ProcessTrainDataLoaderPipeline:
    def __init__(self, config: dict, batch_size: int, buffer_size: int = 8, seed: int | None = None):
        if buffer_size < 1:
            raise ValueError("buffer_size must be positive")
        seed = random.getrandbits(128) if seed is None else seed
        context = mp.get_context("spawn")
        # Closing the trainer's connection requests shutdown, including on death.
        self._connection, self._child_connection = context.Pipe()
        self._slots = context.BoundedSemaphore(2)
        self._process = context.Process(
            target=_produce,
            args=(
                config,
                batch_size,
                buffer_size,
                seed,
                self._child_connection,
                self._slots,
            ),
            name="training-input",
            daemon=True,
        )
        self._started = False
        self._closed = False

    def start(self):
        if self._started or self._closed:
            raise RuntimeError("Loader can only be started once")
        self._process.start()
        self._started = True
        # Only the producer owns this end; its death must produce EOF even mid-message.
        self._child_connection.close()

    def get(self):
        if not self._started or self._closed:
            raise RuntimeError("Loader is not running")
        try:
            kind, value = self._connection.recv()
        except (EOFError, OSError) as error:
            self._process.join(timeout=5)
            if self._process.exitcode is not None:
                raise RuntimeError(f"Training input process exited with code {self._process.exitcode}") from error
            raise RuntimeError("Training input process connection failed") from error
        if kind == "error":
            raise RuntimeError(f"Training input process failed:\n{value}")
        self._slots.release()
        return value

    def stop(self):
        if self._closed:
            return
        # Wake a producer blocked in send() before waiting for it to exit.
        self._connection.close()
        if self._started:
            self._process.join(timeout=10)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=5)
            if self._process.is_alive():
                self._process.kill()
                self._process.join()
        self._process.close()
        self._child_connection.close()
        self._closed = True

    def __enter__(self):
        try:
            self.start()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
        return False

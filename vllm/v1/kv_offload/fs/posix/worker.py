# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""POSIX offloading worker: device <-> pinned host buffer <-> file.

For mounts without GPUDirect Storage (tmpfs, overlayfs, most container
volumes), where the GDS worker refuses to start because it disables cuFile's
compat mode. Each I/O thread owns a pinned staging buffer and a non-blocking
CUDA stream, so copies never serialize against the model's streams.

Files use the GDS worker's layout and naming, so either backend can read the
other's files.
"""

import contextlib
import ctypes
import os
import threading
import uuid
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import CanonicalKVCaches
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.worker import FileOp, ThreadPoolFSWorker

logger = init_logger(__name__)

_H2D = 1
_D2H = 2


def _load_cudart() -> ctypes.CDLL:
    # torch has already loaded the runtime; dlopen by soname returns that copy.
    major = torch.version.cuda.split(".")[0]
    lib = ctypes.CDLL(f"libcudart.so.{major}")
    lib.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
    ]
    lib.cudaMemcpyAsync.restype = ctypes.c_int
    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamSynchronize.restype = ctypes.c_int
    return lib


class _Staging(threading.local):
    buf: torch.Tensor | None = None
    view: memoryview | None = None
    stream: torch.cuda.Stream | None = None


class PosixOffloadingWorker(ThreadPoolFSWorker):
    def __init__(
        self,
        file_mapper: FileMapper,
        blocks_per_file: int,
        device: torch.device,
        kv_caches: CanonicalKVCaches,
        root_dir: str,
        extra_config: dict[str, Any],
    ):
        super().__init__(
            file_mapper=file_mapper,
            blocks_per_file=blocks_per_file,
            device=device,
            max_io_threads=int(extra_config.get("posix_max_io_threads", 16)),
        )
        self._device = device
        self._cudart = _load_cudart()
        self._local = _Staging()
        os.makedirs(root_dir, exist_ok=True)
        logger.info("POSIX offloading worker on %s", root_dir)

    def _staging(self, size: int) -> tuple[memoryview, int, int]:
        st = self._local
        if st.buf is None or st.buf.numel() < size:
            st.buf = torch.empty(max(size, 1 << 20), dtype=torch.uint8, pin_memory=True)
            st.view = memoryview(st.buf.numpy())
        if st.stream is None:
            st.stream = torch.cuda.Stream(device=self._device)
        return st.view, st.buf.data_ptr(), st.stream.cuda_stream

    def _copy(self, dst: int, src: int, size: int, kind: int, stream: int) -> None:
        err = self._cudart.cudaMemcpyAsync(dst, src, size, kind, stream)
        if err == 0:
            err = self._cudart.cudaStreamSynchronize(stream)
        if err != 0:
            raise RuntimeError(f"cuda copy failed: error {err}")

    @staticmethod
    def _touch(file_path: str) -> None:
        # vLLM never deletes these files, so an external cleaner evicts by age.
        # relatime mounts (tmpfs included) record only the first read after a
        # write, so a block read every turn would look idle and be evicted
        # first; stamp mtime on every use instead.
        with contextlib.suppress(OSError):
            os.utime(file_path)

    def write_block(self, file_path: str, ops: list[FileOp]) -> None:
        """Write to a temp file, then rename it into place, so readers never
        see a partial file."""
        # File names are content hashes: an existing file holds this block.
        if os.path.exists(file_path):
            self._touch(file_path)
            return
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        tmp_path = f"{file_path}_{uuid.uuid4().hex}.tmp"
        try:
            fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                for op in ops:
                    view, host, stream = self._staging(op.size_bytes)
                    self._copy(host, op.device_ptr, op.size_bytes, _D2H, stream)
                    done = 0
                    while done < op.size_bytes:
                        done += os.pwrite(
                            fd, view[done : op.size_bytes], op.file_offset + done
                        )
            finally:
                os.close(fd)
            os.replace(tmp_path, file_path)
        except Exception:
            with contextlib.suppress(OSError):
                os.remove(tmp_path)
            raise

    def read_block(self, file_path: str, ops: list[FileOp]) -> None:
        fd = os.open(file_path, os.O_RDONLY)
        try:
            for op in ops:
                view, host, stream = self._staging(op.size_bytes)
                done = 0
                while done < op.size_bytes:
                    n = os.preadv(fd, [view[done : op.size_bytes]], op.file_offset + done)
                    if n == 0:
                        raise RuntimeError(
                            f"short read: {done}/{op.size_bytes} from {file_path}"
                        )
                    done += n
                self._copy(op.device_ptr, host, op.size_bytes, _H2D, stream)
        finally:
            os.close(fd)
        self._touch(file_path)

    def shutdown_backend(self) -> None:
        logger.info("POSIX offloading worker shut down")

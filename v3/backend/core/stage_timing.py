"""Windows 阶段耗时。仅写现有调试日志，不收集输入、模型输出或异常文本。

start_ms 是 UTC 毫秒，供外部采样对时。duration_us 用单调时钟量调用耗时，
不强制显卡同步。device 指目标设备，0 未指定、1 CPU、2 CUDA。call 从 1 起，0 不适用。
ok 只表示该调用有无抛出异常。嵌套阶段不能相加。
"""
from contextlib import contextmanager
import logging
import sys
from time import perf_counter_ns, time_ns


_log = logging.getLogger("tingmo.timing")


@contextmanager
def measure(stage, *, device="", call=0, early=False):
    """stage 只传源码里的固定名称。延迟迭代时，可在第一条结果到达时提前结束。"""
    if sys.platform != "win32":
        yield lambda: None
        return
    start_ms = time_ns() // 1_000_000
    start = perf_counter_ns()

    def finish(ok=True):
        nonlocal start
        if start is None:
            return
        elapsed = (perf_counter_ns() - start) // 1_000
        start = None
        try:
            device_id = 2 if device.startswith("cuda") else int(device == "cpu")
            line = (f"tm_perf {stage} start_ms={start_ms} duration_us={elapsed} "
                    f"device={device_id} call={call:d} ok={int(ok)}")
            if early:
                # 任务日志还没挂载。父进程已将 stderr 收到全局调试日志。
                # print(file=None) 会改写承载任务消息的 stdout。
                if sys.stderr is not None:
                    sys.stderr.write(line + "\n")
                    sys.stderr.flush()
            else:
                _log.debug(line)
        except Exception:
            pass  # 日志通道失败不能改变原操作的结果或异常。

    completed = False
    try:
        yield finish
        completed = True
    finally:
        finish(completed)

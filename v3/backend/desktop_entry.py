"""听墨独立后端的三个入口，共用同一个可执行文件。"""

import multiprocessing
import os
import sys


def main(argv=None):
    multiprocessing.freeze_support()
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--worker"]:
        sys.argv[1:] = argv[1:]
        from backend import worker
        return worker.main()
    if argv[:1] == ["--sound-map"]:
        from backend.core import sound_map
        # 与模块入口一致：看门狗仍在读父进程管道，不能等 Python 回收标准输入。
        os._exit(sound_map.main(argv[1:]))

    from backend.main import run
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())

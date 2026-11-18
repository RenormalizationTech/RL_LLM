"""Clean bounded offline oracle entry; no caller-main or training imports."""

import resource
import sys


def main() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    from cmt_rl.private_truth_worker import _child

    _child(sys.stdin.buffer.read(65537))


if __name__ == "__main__":
    main()

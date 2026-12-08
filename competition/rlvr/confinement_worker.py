"""Fresh privilege drop for a preflighted candidate filesystem and syscall boundary."""

import json
import os
import resource
import sys

from competition.rlvr.sandbox_worker import apply_prctl, apply_seccomp


def main():
    request = json.load(sys.stdin)
    os.umask(0o077)
    os.setgroups([])
    os.setresgid(request["uid"], request["uid"], request["uid"])
    os.setresuid(request["uid"], request["uid"], request["uid"])
    apply_prctl(38, 1)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (request["process_limit"], request["process_limit"]))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    resource.setrlimit(resource.RLIMIT_FSIZE, (request["file_limit_bytes"], request["file_limit_bytes"]))
    resource.setrlimit(resource.RLIMIT_MSGQUEUE, (0, 0))
    apply_seccomp()
    os.chdir(request["cwd"])
    with open("/dev/null", "rb") as feed:
        os.dup2(feed.fileno(), 0)
    os.set_inheritable(request["ready_fd"], False)
    os.write(request["ready_fd"], b"1")
    try:
        os.execve(request["argv"][0], request["argv"], request["environment"])
    except BaseException:
        os.write(request["ready_fd"], b"E")
        raise


if __name__ == "__main__":
    main()

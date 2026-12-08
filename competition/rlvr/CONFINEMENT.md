# Candidate execution boundary

The portable provider is implemented but has not passed its GPU and filesystem
validation. Generated task collection and the verifier endpoint remain disabled.
[The validation script](validate_portable.sh) runs fixed trusted probes before
production collection is enabled.

## Files and processes

Each candidate receives a new leased UID and one writable workspace. The
supervisor keeps sources, credentials, models, hidden cases, references and
reports beneath root-owned mode-0700 directories. The candidate can read public
image files. Its environment contains fixed runtime paths and workspace caches.
Private values enter trusted workers through protected request files rather than
process arguments.

The provider leases POSIX ACL restrictions for that UID on reviewed image and
runtime files. It preserves every other principal's effective permissions and
restores the original ACLs after complete UID cleanup. It scans accessible paths
as the candidate UID before and after those changes, including global procfs
paths and sysfs. Unknown writable objects and directories that can be searched
but not listed abort setup. The scan skips numeric procfs process directories.
Kernel UID checks and the supervisor's non-dumpable state protect their memory,
environments and file descriptors.

Allowed writable interfaces comprise the declared runtime devices, verified
aliases of `/dev/null`, and the three procfs pressure-event files. Linux's
[PSI interface](https://www.kernel.org/doc/Documentation/accounting/psi.rst)
stores each event subscription in its open file and destroys it on close;
[the kernel implementation](https://github.com/torvalds/linux/blob/v6.18/kernel/sched/psi.c)
does not expose scheduler or cgroup configuration through those writes.
The verified sticky message-queue directory needs a separate restriction:
hard and soft `RLIMIT_MSGQUEUE=0` prevent creation through ordinary file opens,
and seccomp denies every POSIX message-queue syscall. Existing queue payloads
cannot be read through ordinary file reads, which expose status metadata.

The worker drops all groups and real, effective and saved IDs before a fresh
exec. No-new-privileges and seccomp prevent privilege changes, namespace escape,
cross-process memory access and Internet sockets. CUDA's local listener uses
Unix `SOCK_SEQPACKET`; stream and sequenced-packet sockets are permitted, while
datagrams and outgoing connections are denied. The readiness pipe closes on a
successful exec and reports an exec failure separately.

All UID descendants remain under resource observation after the leader exits.
Cleanup stops, kills and reaps the complete UID before another episode or the
trusted reference starts. Per-process file and process limits accompany sampled
resident-memory and workspace limits. The sampled limits can overshoot and are
not filesystem quotas or a cgroup memory limit. Job timeouts and the shared cost
ledger also bound each attempt.

## Verifier transport

Candidate endpoints receive a public module bundle and one inherited connected
Unix socket. They receive input tensor storage and return bounded metadata and
bytes. Hidden seeds, expected outputs, case generators, reward paths and timers
stay in the trusted supervisor. The supervisor computes all verdicts and scores.

CUDA IPC requires an explicit input lifetime counter file. The provider checks
its inode and root ownership, grants group access to the leased UID, and keeps
the producer storage alive until every candidate process is gone. It restores
the original counter permissions after cleanup. The candidate receives no write
access to the shared-memory directory. Cross-UID CUDA IPC and empty-storage
handling still need GPU validation.

The packaged reference runs in a separate trusted root process after candidate
cleanup. That branch accepts only the literal reference implementation and the
two declared evaluation modules.

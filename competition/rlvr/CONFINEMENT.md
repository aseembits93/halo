# Candidate execution boundary

The portable provider and complete training grader passed their
[H200 validation](VALIDATION.md). Production endpoint execution is enabled;
every launch still checks the live UID, filesystem, seccomp and IPC boundary.
Unknown host layouts remain fatal setup errors.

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

Graphics modeset and DRM render nodes receive deny-all ACLs for the candidate
UID only when they are root-owned nodes inside the container's `/dev` tmpfs;
device bind mounts are refused. An NVIDIA CTK UUID directory receives a
deny-write ACL only when it is the root-owned, sticky root inode of its own
tmpfs mount. Children still undergo the ordinary inventory. Neither rule grants
another principal new permissions.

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

Two provider sockets need no ACL modification: the exact tmpfs socket binds at
`/run/nvidia-persistenced/socket` (UID/GID 992) and
`/run/nvidia-fabricmanager/socket` (UID/GID 0). Their socket type, mode, ownership,
device, and mount root must match the reviewed records. The filesystem audit
rejects writable parent directories. Ordinary file opens on sockets fail with
`ENXIO`; the candidate cannot chmod or set their access ACLs. Seccomp denies all
timestamp setters, closing the metadata write otherwise permitted by mode 777.
Ownership setters are also denied: a no-op `chown(path, -1, -1)` can request a
ctime update without changing the UID or GID
([Linux ownership changes](https://github.com/torvalds/linux/blob/v6.12/fs/open.c)).
It also denies `connect` and datagram creation: unconnected Unix stream and
sequenced-packet sockets cannot use `sendto` or `sendmsg` to establish a peer
([Linux Unix sockets](https://github.com/torvalds/linux/blob/v6.12/net/unix/af_unix.c)).
The opt-in image test exercises these operations on a synthetic mode-777 socket,
checks its metadata and directory entries remain unchanged, and never mutates
the provider sockets. Unknown socket paths, owners, groups and mounts remain
fatal setup errors.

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
access to the shared-memory directory. The fixed cross-UID CUDA IPC probe and
complete training endpoint passed the [recorded validation](VALIDATION.md),
including empty views over nonzero backing storage. The probe recorded true
zero-byte export metadata; reconstruction of that branch remains unmeasured
on the GPU.

The packaged reference runs in a separate trusted root process after candidate
cleanup. That branch accepts only the literal reference implementation and the
two declared evaluation modules.

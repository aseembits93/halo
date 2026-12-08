# Candidate execution boundary

The portable provider is implemented but has not passed its GPU and filesystem
validation. Generated commands still use the Landlock provider, and the verifier
endpoint remains disabled. [The validation script](validate_portable.sh) runs
fixed trusted probes before either production path changes.

## Files and processes

Each candidate receives a new leased UID and one writable workspace. The
supervisor keeps sources, credentials, models, hidden cases, references and
reports beneath root-owned mode-0700 directories. The candidate can read public
image files. Its environment contains fixed runtime paths and workspace caches.
Private values enter trusted workers through protected request files rather than
process arguments.

The provider removes group and other write access from known shared temporary
directories in the ephemeral job. It then scans accessible paths as the actual
candidate UID, including POSIX ACL effects, global procfs paths and sysfs. Any
writable object outside the workspace must be an explicitly recognized runtime
character device; every other write permission aborts setup. The scan skips
numeric procfs process directories. Kernel UID checks and the supervisor's
non-dumpable state protect their memory, environments and file descriptors.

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

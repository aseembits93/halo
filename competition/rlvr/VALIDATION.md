# Runtime validation

The candidate boundary and complete training grader are validated on one H200
in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Production endpoint execution
is enabled after accepting the immutable evidence below. Every live boundary
check remains mandatory; there is no unconfined fallback.

The validation source is `d83db4a9c330b71c65e29cd362aa6b40666f39d9`. Its command
was `bash competition/rlvr/validate_stack.sh`, in HF job
`codecodes123/6b17828ad4e4160c76202005`. The private artifact dataset revision is
`1ced4db661e7ecf8a8e07eeb0f8db3ebde278268`. The
[local inventory](artifacts/stack-validation-3/source.json) binds every archived
file by SHA-256 and records its remote path. Executable source artifacts retain
their exact bytes under `.py.txt` names.

The provider reported `ERROR / Job timeout` at the 20-minute boundary. The
uploaded [completion record](artifacts/stack-validation-3/completion.json)
reports script exit code 0 and no upload errors. Each accepted phase has its
own successful report. This is evidence of those checks, not a claim that HF
reported a successful job.

| Check | Recorded outcome |
| --- | --- |
| Corrected repository conventions | 21 tests and 2,950 subtests passed |
| Competition CPU suite | 561 passed; 24 explicit integration skips |
| Seccomp and IPC unit checks | 9 passed |
| Real cross-UID CUDA IPC | Mapped values and input preservation passed |
| Portable boundary | 10 tests; 20 privacy checks; 517 per-UID ACL denials |
| Real mini-swe command boundary | 21 tests passed |
| Native Harbor lifecycle and command boundary | 16 tests passed |
| Candidate deadline | Cleanup, CUDA recovery and unchanged input passed |
| Complete training grader | All six fixtures assessed all 48 cases each |
| Reference smoke | TopK, contours and public OpenCV imports passed |

The [training fixture report](artifacts/stack-validation-3/training-probe/report.json)
contains correct, wrong-output and mutation variants for each training task.
Both correct variants passed 48/48 and scored 0.8. Wrong row sums passed 2/48;
wrong dilation passed 4/48, preserving their expected partial credit. Both
mutation variants detected all 48 mutations, including empty views, and scored
zero as ineligible. No model prompts or training corpus were created.

The [deadline report](artifacts/stack-validation-3/deadline-probe/report.json)
records a 0.5-second request deadline, verified UID cleanup, successful trusted
CUDA recovery and unchanged producer input. The
[IPC bookkeeping limitation](EXECUTION_LIMITS.md) and its warning remain in the
evidence. The fixed validators restore the disabled gate in their own process.
Re-run those pre-enablement validators from the validation source revision;
their production-gate refusal is intentional on later enabled revisions.

The [TopK smoke report](artifacts/stack-validation-3/reference-preflight/topk-smoke.json)
records 592.662 seconds for the initial import, compilation and checks, rounded
up from its raw duration. Reference installation preserved the image's model
and training distributions. Both complete original correctness decks and
timing checks remain mandatory in the evaluation job's preflight; these smoke
reports do not replace it.

Earlier [stock Halo training evidence](artifacts/stock-training-validation/source.json)
established optimizer updates, exact resume and finite adapter reload on the
pinned target model. The completed corrected task-training run is recorded below;
the [paired comparison](RESULTS.md) measured no improvement.

## Participant-stopped training pilot

HF job `codecodes123/6b178842d4e4160c762048f2` used source
`fbbead71a7f9a806515e17f7cb9867101b6a41b6`. Its startup passed all 58
standalone-scorer and endpoint tests inside the pinned image. The participant
then requested a stop during collection, and HF reports `CANCELED`.

The [partial archive](artifacts/training-pilot-1/source.json) is pinned to private
dataset revision `ced29c68df1017833aba71a39a7ddae902808003`. It preserves eight
completed episode bindings and protected grades, each with reward zero. Six
episodes left the starter unchanged, one depended on external CUDA files, and
one wrote invalid Python. These are resolved candidate failures. The next
episode is partial; the remaining planned outcomes are unmeasured. No task
optimizer update or model evaluation ran, and no complete-corpus token audit
or all-sixteen-ties result is claimed. Raw trajectories remain at their recorded
immutable private paths. No final job-completion upload was present in this
snapshot.

## Scaffolded contracts

The new [scaffolded study](SCAFFOLDED_STUDY.md) passed validation on one H200
using source `1cfebf268e9c773f8de4e16200a5ce7418f23ff2`. HF job
`codecodes123/6b19b85527757469b97061d9` ran
`bash competition/rlvr/validate_curriculum.sh` in the same pinned image and
reported `COMPLETED`. Its script exited zero. The
[archive](artifacts/curriculum-validation/source.json) binds 24 retained files
to immutable private artifact revision `8d74a26c3636195f36b27695d3feea4d45d473fb`.

Ruff passed. The complete conventions suite passed 768 tests and 4,236
subtests, with four missing-tokenizer-cache skips. The competition CPU suite
passed 691 tests with 24 explicit integration skips. This run did not repeat
the separately enabled mini/Harbor boundary tests recorded above.

The [GPU report](artifacts/curriculum-validation/curriculum-probe/report.json)
uses the enabled production endpoint without changing its gate. Correct,
untouched, wrong-output and mutating fixtures for each new task completed all
48 checks. Both correct fixtures passed 48/48 and earned 0.8. Untouched and
wrong-output fixtures passed 0/48 while remaining policy-eligible. Mutation
fixtures passed 0/48, became policy-ineligible, and recorded input changes in
every check. All negative fixtures earned zero. These 384 checks created no
model prompts or training corpus.

## Corrected prompts and public setup

HF job `codecodes123/6b19c498521aa6716e0507bf` ran
`bash competition/rlvr/validate_corrected.sh` from source
`457dc991819b938edd88d6eeb20d3a10ac6eac60` on one H200 in the same pinned
image. The provider reported `COMPLETED`, and the script exited zero without
upload errors. The [archive](artifacts/corrected-validation/source.json)
preserves the exact reports and logs.

Real public runtime provisioning and anonymous download of the pinned base
model passed. A clean offline child used the production identity and prompt
paths. The corrected affine and row-total prompts contained 1,035 and 1,056
tokens, respectively, with no omitted exchanges or truncation. The probe
sampled no task actions and computed no model score. Its runtime receipt binds
the separate reference-runtime record by hash; the separate record's body was
outside the uploaded output directory.

Ruff passed. The conventions suite passed 768 tests and 4,237 subtests, with
four tokenizer-cache skips. The competition CPU suite passed 806 tests and two
subtests, with 24 explicit integration skips. This run did not repeat the
unchanged grader fixtures or the separately enabled boundary integration tests.

## Completed corrected training

HF job `codecodes123/6b19c739521aa6716e050f33` completed from the same validated
source `457dc991819b938edd88d6eeb20d3a10ac6eac60`. The script exited zero
without upload errors. The [archive](artifacts/corrected-training/source.json)
binds its records to immutable artifact revision
`8a419550b58ef4440fe38f4f0fc8bc5f2a3b336e`.

All sixteen episodes and four groups completed. Eight episodes earned 0.8,
one earned 0.33333333333333337 and seven earned zero. These rewards describe
collection by the unadapted base model. The exact-token audit covered all
sixteen first actions before stock preprocessing removed one tied group.
Halo trained the remaining twelve rows for the three predeclared full-corpus
updates and selected checkpoint 3. Its three gradient norms were finite and
nonzero; 112 adapter tensors changed between checkpoints 1 and 3. Production
reload and sampling passed with finite logits.

The [validation record](artifacts/corrected-training/validation.json) retains
each bound outcome, the gradients and selected adapter hashes. The full raw task
trajectories and selected adapter are public; the
[release receipts](artifacts/public-training-release/anonymous-verification.json)
verify anonymous access. The compact archive's [secret scan](artifacts/corrected-training/secret-scan.json)
found no secrets. The [original-task Harbor comparison](RESULTS.md) is complete.

The converter in this run queried vocabulary size for every recorded token.
The later source reads it once per episode, preserving the same bounds check.
Its focused regression tests passed in the image validation below. Complete
training reproduction on clean base and submission-source checkouts passed
in the completed stock validation recorded below.

## Evaluation artifact upload failure

HF job `codecodes123/6b19d82b521aa6716e053d2f` was canceled after seven
periodic artifact-upload failures. Its [archive](artifacts/evaluation-attempt-1/source.json)
preserves provider logs and the actual canceled status. Runtime preflight passed,
but no run subtree, trial record or model score reached the private artifact
repository. The number of executed trials is unknown.

The job's SDK 1.33.0 refuses upload paths containing a `.cache` component.
Evaluation preparation ran UV with its home inside the uploaded worker folder,
so its default cache could not be persisted. An
[SDK path fixture](artifacts/evaluation-attempt-1/sdk-path-reproduction.json)
reproduces the refusal; the remote exception message and exact rejected filename
were unavailable. The revised uploader excludes cache trees and reports bounded,
token-redacted error details. Evaluation installers use an explicit cache outside
the artifact folder.

## Artifact transport and Linux cleanup

HF job `codecodes123/6b19dc18521aa6716e054627` completed from source
`98776f3fb7a0890dbce91f2a77c0c814bbb5a6fe` on one H200 in the pinned image.
The [archive](artifacts/artifact-transport-validation/source.json) binds 42
uploaded files to immutable revision `69cc04d788b9d38335e508a85f8dec6796b059ee`.
The provider reported `COMPLETED`; the script exited zero with no upload errors.
Both synthetic cache sentinels were absent from the remote inventory, while
their hash-bound receipts were present.

Ruff passed and 2,691 files passed formatting. Conventions passed 768 tests and
4,238 subtests, with four skips. Competition CPU tests passed 824 tests and 43
subtests, with 24 explicit integration skips. All four Linux cleanup probes
passed against the finalized stock reproduction command, including SIGALRM
and SIGTERM during process startup. Their child process groups were gone.
These were synthetic lifecycle checks; the job trained and scored no model.

The fixed Harbor evaluation restarted as job `6b19de99521aa6716e054c3b` from
the validated source. Its 29 input files are byte-identical to the first
attempt's inputs. The checkpoint, original tasks, prompts, seeds, rewards and
12-trial schedule remained unchanged. The completed
[archive](artifacts/corrected-evaluation/source.json) preserves every trial,
the full reference preflight, bootstrap exit zero and no upload errors.
[Results](RESULTS.md) distinguish the model failures from passing reference
checks. The release scan's eight findings were source hashes, verified against
the public Harbor 0.27.0 wheel; none remain unresolved.

## Stock reproduction temporary-path failure

Job `6b19f03c521aa6716e057535` passed the clean-checkout gates, Ruff, 768
conventions tests, 824 competition CPU tests and four Linux cleanup probes.
Anonymous public downloads and the exact-token audit also passed, retaining
twelve rows from all sixteen recorded episodes. Base training then stopped
during chat-template mapping with `OSError: AF_UNIX path too long`.

The literal command set `TMPDIR` to a nested run directory whose pathname was
already 108 bytes. The multiprocessing manager appended its listener path,
exceeding Linux's 107-byte pathname-socket limit. No optimizer update completed,
and head training never started. The corpus, training recipe and Halo trainer
remain unchanged.

The [complete failed-attempt archive](artifacts/stock-reproduction-attempt-1/source.json)
retains all 148 uploaded files at immutable revision
`3d5ea3386e7965efc996bc090564d4b07f919c25`. Provider status is `ERROR`, bootstrap
exit is 1 and upload errors are absent. Actual child groups were gone without
forced kills; the failure path still reports `isolation_verified: false`.
The two forced-kill records belong to passing fault-injection fixtures and are
preserved as such. That first attempt did not reproduce training successfully.

## Completed stock reproduction

Job `6b1a07d727757469b97126c0` completed the unchanged three-update recipe
on clean public base `d18283633f241412d888c2d9a3c3858698be38bd` and head
`25c9e3743da05049916171d3324210b84f3658dc` in the same H200 job and Halo
1.3.0 image. The [archive](artifacts/stock-reproduction-completed/source.json)
binds 222 uploaded files to immutable revision
`7b3ace959274f37c2b88a97743220a827717b616`. Provider status was `COMPLETED`,
bootstrap exited zero and no upload errors were reported.

Full Ruff passed. Conventions passed 768 tests and 4,238 subtests, with four
cache skips. The selected competition CPU suite passed 828 tests and 44 subtests,
with 24 explicit integration skips. The new long-temporary-path regression
passed with real multiprocess and dataset mapping, and all four Linux lifecycle
probes passed. SIGALRM and SIGTERM startup cases preserved their original
errors and left no child groups. Intentional forced kills in fault-injection
fixtures are retained separately; production cleanup used no forced kills.

Each invocation audited all sixteen raw first actions without token mismatches,
retained twelve rows, completed three full-corpus updates and selected
checkpoint 3. All three gradient norms were positive and finite, 112 adapter
tensors changed between checkpoints 1 and 3, and reload logits were finite.
The [validation receipt](artifacts/stock-reproduction-completed/validation.json)
includes host checks of all six retained safe adapter files. Optimizer and RNG
pickle files were not retained; their inventory hashes are explicitly recorded
as producer evidence only. The same limitation applies to the trainer's nested
`checkpoints/log/run.log`, which was inventoried but not uploaded.

Cold-base outer wall time was 107.65312951098895 seconds and warm-head outer
wall time was 84.526513927005 seconds. The literal's own timers recorded
107.5652940350119 and 84.41565350300516 seconds, respectively.
[Stock reproduction](STOCK_REPRODUCTION.md) defines their scope and the upward
two-minute manifest value. Different cache states prevent a speedup inference.
These runs measured no task score, claimed no bitwise equality and did not
replace the evaluated public adapter.

The first host archive checker refused the legitimate nested log inventory
entry. An exact-name allowance aligned it with the producer's existing recursive
inventory; the checkpoint, tensor, gradient, source and hash checks remained
unchanged. A fresh complete archive then passed against the same immutable GPU
artifacts. No GPU retry or training change was required for this archive fix.

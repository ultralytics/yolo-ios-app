# AGENTS.md

## Core Principles

**Delete > Replace > Add.** The best change removes code, the next best edits what exists, and new code is the last resort, because every line kept costs review, maintenance and runtime. Duplicated code, and work spent improving code that should not exist, are our most common failures. Apply these to code you write and to code you review:

1. **Question it first.** Reason from first principles, not from the code or request as given: what real problem does this solve, and what breaks without it? Never optimize, extend or fix something that should not exist. When it solves no real problem for anyone, outside users included, delete it if it is in scope, otherwise say so before building on it.
2. **Deduplicate: modify existing code before adding new code.** Most duplication is new code written where existing code should have changed. Before adding a function, component, route, setting, workflow or file, search the whole repository for code that already does the job or nearly does it. Search for what the code does (the calls, constants, messages and strings it would contain), because a copy rarely has the same name. Then change that code to cover the new case: add a parameter or hook, or extract the shared part and call it from both places. Never copy a function, parent method or component to change one step, and never paste the same block into several places. When you add a shared owner, move every existing copy to it and delete the old code in the same PR. When the same change belongs in two copies, merge them first. Before opening a PR, compare every addition with the rest of the diff and with existing code outside it, and merge any copies. Keep two similar pieces only when they must behave differently, cannot share code, or merging them would leave more code, never because merging them is more work.
3. **Fix causes, not symptoms, without growing the code.** Change the code that causes the problem instead of hiding it behind a guard, flag, retry or `try/except`, or keeping two copies of state in sync. A bug fix should add no net lines of code, not counting docs and comments: correct the faulty lines, or delete what made the bug possible. If it cannot, add the fewest lines that solve it, and be able to say what breaks without each one.
4. **Keep it small: every line must earn its place.** Build the simplest complete solution to the problem at hand: no speculative options, compatibility shims, helpers with one caller, handling for states that cannot occur, or unrelated cleanup. There is no fixed line limit, but the more code a PR adds, not counting docs and comments, the stronger its reason must be for why it cannot be smaller. Add a test only for a high-risk path that existing tests miss.
5. **Keep it fast.** Do not add latency, memory, network calls, bundle size or cost that the result does not need. Look for repeated work, extra requests and queries, and sequential calls that could be batched. When you touch a hot path or claim a speedup, measure the complete operation before and after, and drop an optimization that does not earn its code.
6. **Ship it working.** Keep existing behavior unless removing it is the point of the change and the evidence shows nobody needs it. Run the real changed path, but never against production, remove everything the change leaves unused, and say what you did not verify.

**Review gate: duplication comes first, before looking for bugs.** Take each function, method, component, route, script and block of several lines the diff under review adds, one by one but with the searches batched, and search for its twin as principle 2 describes: in the rest of its file and parent class, elsewhere in the diff, and in the rest of the repository. Report every twin as a blocking finding, with the other copy's `file:line` and the change that leaves one owner, unless the code shows that a principle 2 exception applies. Then ask whether each addition should exist at all, whether deleting or modifying existing code would have been enough, and whether it makes anything measurably slower than the result needs. Those are blocking findings too, never suggestions. Judge the code, not the PR's title or description: they may be missing, outdated or wrong, and that is never a finding.

**Follow-up reviews finish a review, they do not start it over.** Check that earlier findings are settled, then review everything that changed since the last review as strictly as the first time, including fixes the reviewer asked for. On code that was already reviewed, raise something new only if it is HIGH or CRITICAL. Accept a maintainer's decision, and any rejection that holds up in the code. In every review, give the smallest fix for each finding, preferably one that deletes or changes lines, and never ask for a guard, option, test or abstraction that the problem does not need.

## PR Workflow

Work on a feature branch in a new git worktree (`git fetch origin main && git worktree add --no-track ../<name> -b <branch> origin/main`), because the primary checkout may hold in-flight work. Read your full diff against the Core Principles and fix what you find, then open a PR. Never push to `main` and never force-push. After opening a PR:

1. **Wait for the `actions` check and the review**, then pull. The check pushes an auto-format commit when needed. `UltralyticsAssistant` posts the opening review, except on PRs opened by bots or by that account. Every push runs the check, so a green check does not mean that a review you requested has arrived: look for the review itself.
2. **Handle every finding**, from `UltralyticsAssistant` and from people, suggestions included. Check each one against the code and the Core Principles first, since reviewers can be wrong:
   - **Accept:** fix it at its owner, everywhere it applies, push all fixes together, and reply with the commit.
   - **Reject:** reply with the evidence. Reject a finding whose fix would add code for a case that does not happen.
   - **Do not let fixes grow the PR.** Look first for the fix that deletes or changes code. When a round of fixes adds more code than it removes, ask whether the code that attracts the findings should exist at all.

   Reply in the finding's own thread and resolve it, or in the PR discussion if it has no thread. When you reject a person's finding, leave it for them to resolve. Silence is not an answer: the next review reads those replies.

3. **Request a new review** (`gh pr edit <number> --add-reviewer UltralyticsAssistant`) once your fixes are pushed, your replies are posted and the `actions` check for that push has finished, because a push does not start one. Then repeat from step 1. Skip it on that account's own PRs, when its last review left nothing blocking open on the live head, or when no commit or reply followed that review. Make **at most 3 requests per PR**, counting everyone's. Never flip code back and forth between findings: keep the version that fits the Core Principles and say why in the thread. Handle the last requested review like the others, then stop requesting. If a serious finding is still open, the approach is usually wrong: reconsider the change from principle 1, and comment on the PR with what is open and what you recommend, for a maintainer to decide.
4. **Read the full diff once more** against the Core Principles, or have a fresh agent do it when the automated review failed or did not run. Call the PR ready, or merge it, only when that read is clean on the live head, checks pass, every finding is answered, and no serious finding or person's objection is open.
5. **Share the branch.** Bots and people push to it too: `git pull --rebase` before pushing, and never reset or revert commits you did not author.
6. **Clean up after the merge:** remove the PR's worktree and branch, and fast-forward local `main` if nobody is working in it.

## Releases and dependents

- **A merged version bump ships to the public App Store with no further approval.** When `MARKETING_VERSION` changes, `publish.yml` tags, creates the GitHub release, writes "What's New" from its notes, and submits the iPhone/iPad, Mac and Vision Pro builds for review with automatic release. A merge without a bump releases nothing, so unreleased changes wait for the next one.
- To release, change both `MARKETING_VERSION` lines in `YOLOiOSApp/YOLOiOSApp.xcodeproj/project.pbxproj` and the Swift package `from:` version in `README.md`, `README.zh-CN.md` and `Sources/UltralyticsYOLO/README.md`. Leave `CFBundleVersion` alone: Xcode Cloud replaces it.
- `publish.yml` runs only for pushes and manual runs by `glenn-jocher`. A bump merged by another account is skipped without an error and ships with that account's next push.
- The builds come from an Xcode Cloud workflow configured in App Store Connect, not here, which the force-pushed `testflight` branch triggers. It needs an archive action for each platform and Xcode 27, or the iOS 27 code compiles out without an error. To retry a failed submission, re-run the failed jobs, or run the workflow by hand with `release` on and `testflight` off.
- **The `v8.3.0` release assets are live production files.** Xcode Cloud bundles the nano models from them, and installed apps, the Swift package and the Flutter plugin download the rest. `scripts/export-models.py --upload` overwrites them at once, so never run it, or delete or rename an asset, unless a maintainer asked for exactly that.
- Devices keep an asset they already downloaded, so replacing one in place needs a new revision for its format in three caches: `YOLOModelCache.swift`, `ModelCacheManager` in `ModelDownloadManager.swift`, and `yolo_model_resolver.dart` in `ultralytics/yolo-flutter-app`.
- `ultralytics/yolo-flutter-app` accepts every release of this package from its minimum version up to 9.0, so each release can reach Flutter apps without a change there. Breaking public API, or raising the minimum iOS version above the plugin's 13, needs 9.0. Search that repository before you remove or change a `public` symbol: some exist only for it, and Periphery does not report unused public code. It also has its own copies of `YOLOView`, `YOLOCamera` and `VideoCapture`, so check whether a camera or overlay fix is needed there too.

## Conventions

- Results must match Ultralytics Python `predict`: NMS defaults, input resizing, rotated NMS and annotation colors follow the `ultralytics` package. Take values and formulas from its source, and change them there first.
- Task order is `detect, segment, semantic, depth, classify, pose, obb` in every table, list and script.
- `README.zh-CN.md` is the translation of `README.md`: change both.
- Core ML stays the default on iPhone, iPad and Mac, and Core AI an opt-in, until the criteria in issue #320 are met.
- Before a speed change, read `docs/performance.md`: it records what was tried and rejected, and Mac results have picked the wrong winner before. Measure on an iPhone and record the result there.

## Verifying a change

- `swift test` cannot build this UIKit package. Run `bash scripts/download-models.sh` first (the test target does not build without the models), then the `xcodebuild` test command from `ci.yml` on an iOS simulator. On a Mac destination the `YOLOView` tests fail, because the package tests have no host app.
- No simulator has a camera or `CoreAI.framework`, so no test covers capture devices or Core AI inference. Say so in the PR when a camera or Core AI change was not run on a device.
- CI does not build `ExampleApps/`, which use the package from this checkout. Build them after a public API change.
- The `test` and `device` jobs use Xcode 27 and `periphery` uses Xcode 26, so code that needs the iOS 27 SDK also needs `#if compiler(>=6.4)` or `#if canImport(CoreAI)`.

## Pitfalls

- Core ML may pad output rows and return Float16. Index an `MLMultiArray` by its `strides` and check `dataType`. The official 640 models have no padding, so also test a 320 or 416 export.
- The official Core ML models ignore the IoU threshold because their head needs no NMS. Reproduce IoU bugs with a YOLO11 model, an `nms=None` export or a Core AI asset.
- App developers run Debug builds, where a Swift loop over every tensor value can be 20 times slower. Use Accelerate for those loops.

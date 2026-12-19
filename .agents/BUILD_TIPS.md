# Zest Compiler Build Tips

## Fast Dev & Verification Build (~9.6s)

Use Zig's self-hosted x86_64 backend + native-only dev env + `-Dno-lib` during compiler development (`src/Zest*.zig`):

```bash
zest build -Doptimize=ReleaseFast -Denable-llvm=false -Duse-llvm=false -Ddev=x86_64-linux -Dno-lib
```

- **Build time:** ~9.6s (vs ~11m52s for full LLVM `ReleaseFast`)
- **Full safety suite (`479` checks):** ~10.9s
- Drop `-Dno-lib` whenever editing files under `lib/std/` (e.g. `lib/std/zest.zig` or `lib/std/Build/`).

## Full Optimized Release Binary (~11–12m)

Only needed when cutting a final multi-target LLVM-optimized binary (runs the 479-check suite in ~1.4s):

```bash
zest build -Doptimize=ReleaseFast -Denable-llvm=false -Dno-langref
```

## Running Tests

```bash
./zest-out/bin/zest run zest-tests/runner.zig -- --compiler ./zest-out/bin/zest
./zest-out/bin/zest run zest-tests/runner.zig -- --infra --compiler ./zest-out/bin/zest
```

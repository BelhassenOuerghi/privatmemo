# How this repository is developed

PrivatMemo is a one-person project, and it is still run the way a team project would be, so that every change is small, checked and explained.

## The loop for every change

1. **Issue.** Work starts from an issue that says what is needed and why.
2. **Branch.** One branch per change, cut from `main`: `feat/…`, `fix/…`, `docs/…`, `ci/…`, `chore/…` or `refactor/…`.
3. **Commits.** [Conventional Commits](https://www.conventionalcommits.org/): `feat(core): replace memories that are contradicted`.
4. **Pull request.** Opened against `main` with the template filled in. `main` is protected: nothing is pushed to it directly.
5. **CI.** GitHub Actions runs lint, typecheck, the tests with coverage, and the build. The coverage table is posted on the pull request.
6. **Review.** Every pull request gets a full review pass over its diff before it is merged, looking for wrong results on realistic input, unsafe handling of untrusted input, and claims the code does not honour. Findings are recorded on the pull request and fixed in new commits on the same branch, so the review trail stays readable.
7. **Merge.** Squash merge once CI is green and the review findings are resolved. One commit on `main` per pull request.

## Running the checks locally

```bash
pnpm install
pnpm check      # lint, typecheck, tests with coverage, build
pnpm format     # fix formatting and safe lint issues
```

## What counts as done

- The behaviour is covered by a test, or the pull request says why it cannot be.
- Nothing is claimed in the README or the app that the code does not do yet. Planned work is labelled as planned.
- No secret, key or personal data is committed. Local secrets live in `.dev.vars`, which is git-ignored.

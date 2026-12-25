# Coding Standards Checklist (apply to every code change)

1. `[lint]` **File Split**: 1 primary responsibility per file (`> 300 LOC` = WARN, `> 450 LOC` = FAIL).
2. `[type]` **Disciplined Coding**:
   - **Feature**: `Domain` (entities, narrow ports, `DomainError`) -> `Data` (DTO/Entity, Mappers, RepoImpl) -> `State Holder` (Sealed `UiState`, `Intent`) -> `Stateless UI` -> `DI/Nav`.
   - **Bugfix**: Fix root cause + regression test. Ban blind `try/catch`, arbitrary delays, and unsafe casts.
   - `[lint]` **No Leftovers**: Ban `// TODO`, fake production returns, unused imports, or swallowed `CancellationException`/`CancelledError`. 
3. `[check]` **Security**: Zero hardcoded secrets, parameterized queries, validated input, redacted logs. Audit diff for race conditions, N+1 queries, and unbounded lists.
4. `[check]` **Tests**: Cover happy path, empty state, offline/error mapping, and invalid inputs using fast in-memory Fakes. Run `pytest tests/modules/<module>/test_<name>.py -k '<test_fn>'` and `ruff check . && ruff format --check . && mypy --strict src` until green; run `project_pro.py audit` before delivery.

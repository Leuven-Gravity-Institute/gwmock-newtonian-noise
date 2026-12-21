# Contributing to gwmock-newtonian-noise

🎉 Thank you for your interest in contributing to `gwmock-newtonian-noise`! Your
ideas, fixes, and improvements are welcome and appreciated.

Whether you’re fixing a typo, reporting a bug, suggesting a feature, or
submitting a pull request—this guide will help you get started.

## How to Contribute

<!-- prettier-ignore-start -->

1. Open an Issue

    - Have a question, bug report, or feature suggestion?
    [Open an issue](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/issues/new/choose)
    and describe your idea clearly.
    - Check for existing issues before opening a new one.

2. Fork and Clone the Repository

    ```shell
    git clone git@github.com:<username>/gwmock-newtonian-noise.git
    cd gwmock-newtonian-noise
    ```

3. Set Up Your Environment

    We recommend using uv to manage virtual environments for installing `gwmock-newtonian-noise`.
    If you don't have uv installed, you can install it with pip. See the project pages for more details:

    - Install via pip: `pip install --upgrade pip && pip install uv`
    - Project pages: [uv on PyPI](https://pypi.org/project/uv/) | [uv on GitHub](https://github.com/astral-sh/uv)
    - Full documentation and usage guide: [uv docs](https://docs.astral.sh/uv/)

    ```shell
    uv sync --extra dev
    ```

4. Set Up Pre-commit Hooks

    We use [prek](https://github.com/j178/prek), a drop-in replacement for
    **pre-commit**, to ensure code quality and consistency. After syncing
    dependencies, run:

    ```shell
    uv run prek install
    ```

    This installs hooks so formatting, linting, and other checks run when you
    commit.

    Pull request titles are validated in GitHub Actions (see
    `.github/workflows/semantic_pull_request.yml`) using the same Conventional
    Commit vocabulary described under [Commit Message Guidelines](#commit-message-guidelines).

    > [!IMPORTANT]
    > The changelog is auto-generated from commits. Use Conventional Commits
    > locally so `git-cliff` can classify changes, and match that style in PR
    > titles so CI passes.

5. Create a New Branch

    Give it a meaningful name like fix-typo-in-docs or feature-add-summary-option.

6. Make Changes

    - Write clear, concise, and well-documented code.
    - Follow [PEP 8](https://pep8.org/) style conventions.
    - Add or update unit tests when applicable.
    - **Keep changes atomic and focused**: one type of change per commit
      (e.g., do not mix refactoring with feature addition).

7. Run Tests

    Ensure that all tests pass before opening a pull request:

    ```shell
    uv run pytest
    ```

    Tests mirror the package: `tests/<area>/test_<module>.py` covers
    `src/gwmock_newtonian_noise/<area>/<module>.py`.

    | Folder | Covers |
    | ------ | ------ |
    | `core/` | top-level modules: config, covariance, provenance, rng, sampling, CSD convention, import |
    | `seismic/`, `detector/`, `twelve/`, `witness/`, `families/` | the subpackage of the same name |
    | `backends/` | joint backends (`joint.py`, `simulator.py`, `adapter.py`), registry, conformance |
    | `cli/`, `release/` | the Typer CLI; `scripts/release_version.py` |

    Shared fixtures live in `tests/conftest.py`; a helper used by one area goes in `<area>/_fixtures.py`
    and is imported as `from tests.<area>._fixtures import ...`. Mark each unit test file with
    `pytestmark = pytest.mark.unit`; integration or slow tests belong in a future `tests/integration/`.
    `tests/smoke_test.py` stays at the top level because the publish workflows call it by path.

    Mutation testing checks that the tests actually fail when the code is wrong. It mutates a copy of
    the source under `mutants/` and is much slower than the unit suite, so run it on the code you
    touched rather than the whole package:

    ```shell
    uv run mutmut run                     # whole package
    uv run mutmut results                 # list surviving mutants
    uv run mutmut show <mutant-name>      # diff of one survivor
    uv run mutmut browse                  # interactive results browser

    # `run` also takes mutant-name globs, so a single module can be targeted; names are the
    # dotted module path plus the mutated function, as printed by `mutmut results`.
    uv run mutmut run 'gwmock_newtonian_noise.cli.main.*'
    ```

    A surviving mutant is a change to the source that no test noticed. Either add the test that
    catches it, or convince yourself the mutant is equivalent to the original.

8. Open a Pull Request

    Clearly describe the motivation and scope of your change. Link it to the relevant issue if applicable.
    The pull request titles should match the [Conventional Commits spec](https://www.conventionalcommits.org/).

<!-- prettier-ignore-end -->

## Commit Message Guidelines

**Why this matters:** Our changelog is automatically generated from commit
messages using git-cliff. Commit messages must follow the Conventional Commits
format and adhere to strict rules.

### Rules

<!-- prettier-ignore-start -->

1. **One type of change per commit**

    - Do not mix different types of changes (e.g., bug fixes, features, refactoring) in a single commit.
    - Example: if you refactor code AND add a feature, make two separate commits.

2. **Descriptive and meaningful messages**

    - Describe _what_ changed and _why_, not just _what_ was edited.
    - Avoid vague messages like "fix bug" or "update code";
      instead use "fix: prevent signal saturation in noise simulation" or "feat: add support for multi-detector frame merging".

3. **Follow Conventional Commits format**

    - All commit messages must follow the [Conventional Commits](https://www.conventionalcommits.org/) standard.
    - Format: `<type>(<scope>): <subject>`
    - Allowed types:
        - build: Changes that affect the build system or external dependencies
        - ci: Changes to our CI configuration files and scripts
        - docs: Documentation only changes
        - feat: A new feature
        - fix: A bug fix
        - perf: A code change that improves performance
        - refactor: A code change that neither fixes a bug nor adds a feature
        - style: Changes that do not affect the meaning of the code (white-space, formatting, missing semi-colons, etc.)
        - test: Adding missing tests or correcting existing tests
    - Example:

        ```text
        feat(signal): add BBH waveform generation for aligned-spin systems

        This commit introduces support for aligned-spin binary black hole
        waveforms using PyCBC, enabling more realistic simulations.
        ```

    - PR titles are checked automatically in the **Lint PR** workflow.

<!-- prettier-ignore-end -->

### Examples

✅ **Good commits:**

```text
feat(parser): add support for YAML configuration files
fix(logger): prevent crash on empty log messages
docs(readme): update installation instructions for clarity
refactor(utils): simplify data processing pipeline
```

❌ **Bad commits:**

```text
fixed stuff
wip: many changes
update code
more fixes (no type/scope)
```

## Writing a tutorial

Tutorials are Markdown pages in `docs/` with a script in `docs/examples/` that
the tests run. No notebooks and no figures.

- **Page outline.** Goal (one paragraph: what the reader gets), prerequisites
  (install, earlier pages), steps (the script, included with
  `--8<-- "docs/examples/<name>.py"` in a `python` block, and what each part
  does), output, next steps (links). Put `<!-- fmt:off -->` and
  `<!-- prettier-ignore -->` before that block and `<!-- fmt:on -->` after it,
  as in `docs/quickstart.md`, so that ruff and prettier leave the include line
  alone.
- **Script.** One file `docs/examples/<name>.py` with a module docstring that
  says what it shows and how to run it. It prints what the reader should look
  at, deterministically: a fixed seed, rounded numbers, no timings, no paths.
- **Output block.** The page shows the printed output in one `text` block
  between `<!-- output:<name>:start -->` and `<!-- output:<name>:end -->`. A
  test calls the `docs_example` fixture of `tests/docs/conftest.py`, e.g.
  `docs_example("<name>.py", "<page>.md", "<name>")`: it runs the script in a
  fresh single-thread interpreter and fails if the output differs from the
  block. After changing the script, paste its new output into the block.
- **Runtime.** Under 30 s on one core (`OMP_NUM_THREADS=1`). Use small sampling
  rates and short durations; the covariance step evaluates the model at every
  frequency bin.
- **Values.** Every parameter value is illustrative and labelled as such. No
  site defaults and no real detector curves; presets are provisional and the
  page says so.
- **Sources.** Cite only published or arXiv papers.
- **Navigation.** Add the page to `nav` in `zensical.toml` in the same change,
  under "Tutorials" (create the section with its first page).

## 💡 Tips

- Be kind and constructive in your communication.
- Keep PRs focused and atomic—smaller changes are easier to review.
- Document new features and update existing docs if needed.
- Tag your PR with relevant labels if you can.

## Licensing

By contributing, you agree that your contributions will be licensed under the
project’s 3-Clause BSD License.

---

Thanks again for being part of the `gwmock-newtonian-noise` community!

---

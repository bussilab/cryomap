# How to contribute

We welcome all contributions to CryoMap!

Contributions can take many forms, such as:

* sharing bug reports or feature requests through the [Issue Tracker](https://github.com/bussilab/cryomap/issues)
* asking or answering questions, or otherwise joining in on discussions
* adding bug fixes, new features, or otherwise improving the code
* adding or improving documentation

The second two options both involve making a [pull request](https://github.com/bussilab/cryomap/pulls) .

There are many existing guides on how to make a contribution to an open
source project on GitHub. In short, the steps are to:

  * Ensure that you have a [GitHub account](https://github.com/signup/free)
  * [Fork](https://help.github.com/articles/fork-a-repo/) the repository into your own account
  * On your local machine, [clone](https://help.github.com/articles/cloning-a-repository/) your fork
  * Create a development environment from source, following the Installation from source instructions
  * Create a new branch off the `main` branch with a meaningful name (e.g. ``git checkout -b fix-issue-39``)
  * Add your modifications to the code or documentation
  * Add tests if modifying the code
  * Commit and push changes to GitHub, and open a pull request

## Validation suite

`pytest` runs the regular tests. The validation tests in
`cryomap/tests/validation/` compare cryomap with external references (the
[EMMIVox](https://github.com/COSBlab/EMMIVox) scripts and `cryomap.legacy`). They
are skipped unless requested:

```bash
uv sync --extra test --extra validation
uv run pytest --validation                # regular + validation tests
uv run pytest --validation -m validation  # validation tests only
```

The EMMIVox scripts are downloaded at the commit pinned in
`cryomap/tests/validation/conftest.py` and cached in `.pytest_cache`. Set
`CRYOMAP_EMMIVOX_SCRIPTS` to a local directory holding them to work offline, or
`CRYOMAP_EMMIVOX_REF` to test another commit or branch. The scripts run on the GPU
when torch sees one; if your torch build doesn't support it, hide it with
`CUDA_VISIBLE_DEVICES=`.

Guides such as the [MDAnalysis User Guide](https://userguide.mdanalysis.org/stable/contributing.html)
have been written in much more detail to go through these steps more thoroughly.
We strongly encourage you to check those for help, and we welcome any questions.
Thank you for your contribution!
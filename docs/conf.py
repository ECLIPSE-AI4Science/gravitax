"""Sphinx configuration for the documentation site (Furo theme, Markdown via MyST)."""

import os
import sys

# Make the package importable for autodoc when building from a source checkout.
sys.path.insert(0, os.path.abspath(".."))

project = "GRAVITAX"
author = "Alessio Spurio Mancini"
copyright = "2026, Alessio Spurio Mancini"
release = "1.0.0"
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
]
root_doc = "contents"
exclude_patterns = ["_build"]
myst_heading_anchors = 3
myst_enable_extensions = ["fieldlist"]

# The documentation build does not need the numerical stack.
autodoc_mock_imports = ["jax", "jaxlib", "gradsolve"]
autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = True

html_theme = "furo"
html_title = "GRAVITAX"
html_theme_options = {
    "source_repository": "https://github.com/ECLIPSE-AI4Science/gravitax",
    "source_branch": "main",
    "source_directory": "docs/",
}

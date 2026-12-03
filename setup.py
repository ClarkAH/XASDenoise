from setuptools import setup, find_packages
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def read_requirements(name="requirements.txt"):
    """Requirement lines of a requirements file (comments and blank lines skipped)."""
    with open(os.path.join(HERE, name), "r") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


# Installation options
#
# Core installation (regular denoisers, regridding, preprocessing, examples):
#     pip install .
# With the machine-learning denoisers (Gaussian process, autoencoder), which need PyTorch and GPyTorch:
#     pip install ".[ml]"
#   (the previous switch still works too:  XASDENOISE_WITH_ML=1 pip install .)
# Without the example scripts and data:
#     XASDENOISE_WITH_EXAMPLES=0 pip install .
#
# The requirements are minimum versions (requirements.txt, requirements-ml.txt); newer versions are used
# when available.
WITH_ML = os.getenv("XASDENOISE_WITH_ML", "0") == "1"
WITH_EXAMPLES = os.getenv("XASDENOISE_WITH_EXAMPLES", "1") == "1"

install_requires = read_requirements()
ml_requires = read_requirements("requirements-ml.txt")
if WITH_ML:
    install_requires = install_requires + ml_requires

# Exclude examples package when requested
exclude_pkgs = ["xasdenoise.examples*"] if not WITH_EXAMPLES else []

setup(
    name="XASDenoise",
    version="0.1.0",
    description="X-ray Absorption Spectroscopy Denoising Package",
    author="Tomas Aidukas",
    author_email="tomasaiduk@gmail.com",
    packages=find_packages(include=["xasdenoise", "xasdenoise.*"], exclude=exclude_pkgs),
    install_requires=install_requires,
    extras_require={"ml": ml_requires},
    include_package_data=WITH_EXAMPLES,
    python_requires=">=3.11",
    license="MIT",
    classifiers=[
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
)

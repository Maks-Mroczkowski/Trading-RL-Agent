from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="rl-trading-agent",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="RL-Powered Auto-Trading System using JAX and AWS",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/Trading_Agent",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Financial and Insurance Industry",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.9",
    install_requires=[
        "jax>=0.4.23",
        "jaxlib>=0.4.23",
        "flax>=0.8.0",
        "optax>=0.1.9",
        "numpy>=1.26.0",
        "pandas>=2.1.0",
        "gymnasium>=0.29.0",
        "boto3>=1.34.0",
        "pyyaml>=6.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=24.1.0",
            "flake8>=7.0.0",
            "mypy>=1.8.0",
        ],
    },
)

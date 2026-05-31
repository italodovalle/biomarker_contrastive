from setuptools import setup, find_packages

setup(
    name = 'biomarker_contrastive',
    version = '0.1',
    decription = 'Contrastive Learning For Biomarker Discovery',
    author = 'Italo do Valle',
    author_email = 'italodovalle@gmail.com',
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires = open('requirements.txt', 'r').read().splitlines(),
    scripts=[
        "bin/biomarker_contrastive.py",
        "bin/biomarker_baseline.py",
    ],
    zip_safe = False
)
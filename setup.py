from setuptools import setup, find_packages
from typing import List

HYPEN_E_DOT = "-e ."


def get_requirements(file_path: str) -> List[str]:
    requirements = []

    with open(file_path, "r") as file:
        requirements = file.readlines()

    requirements = [
        requirement.strip()
        for requirement in requirements
        if requirement.strip() and requirement.strip() != HYPEN_E_DOT
    ]

    return requirements


setup(
    name="customer-segmentation",
    version="0.0.1",
    author="Pratibha Sarkar",
    author_email="pratibhasarkar922@gmail.com",
    packages=find_packages(),
    install_requires=get_requirements("requirements.txt")
)
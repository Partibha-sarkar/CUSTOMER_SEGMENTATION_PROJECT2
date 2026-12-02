# It tells Python how our project is structured and how it can be installed as a package
from setuptools import setup , find_packages
from typing import List

hypen_dot_e = "-e ."
def get_requirements(file_path : str) -> List[str]:
    '''
    This functions returns the list of all the requirements
    '''
    requirements = []

    with open(file_path) as file_obj:
        requirements = file_obj.readlines()
        requirements = [req.replace("\n" , "" ) for req in requirements ]

        if hypen_dot_e in requirements:
            requirements.remove(hypen_dot_e)

    return requirements

setup(
    name = "Customer Segmentation" ,
    version = "0.0.1" ,
    author = "Pratibha Sarkar" ,
    email = "pratibhasarkar922@gmail.com" ,
    packages = find_packages() ,
    install_requires = get_requirements("requirements.txt")
)

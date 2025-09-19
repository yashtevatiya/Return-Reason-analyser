from setuptools import setup, find_packages

setup(
    name='return_reason_analyzer',
    version='1.0.0',
    description='Analyze product return reasons using NLP and Vision-Language Models',
    author='Your Name',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'transformers',
        'torch',
        'sentencepiece',
        'Pillow',
        'requests',
        'pandas',
        'scikit-learn',
        'matplotlib',
        'seaborn'
    ],
    python_requires='>=3.8',
)

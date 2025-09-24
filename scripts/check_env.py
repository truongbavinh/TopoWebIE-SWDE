#!/usr/bin/env python3
import torch, transformers, bs4, sklearn, numpy, pandas
import sys

def main():
    print("Python:", sys.version.replace("\n"," "))
    print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
    print("transformers:", transformers.__version__)
    print("bs4:", bs4.__version__)
    print("sklearn:", sklearn.__version__)
    print("numpy:", numpy.__version__)
    print("pandas:", pandas.__version__)

if __name__ == "__main__":
    main()

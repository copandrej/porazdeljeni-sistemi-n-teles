#!/bin/bash
gcc -g -Wall -fopenmp -o ser2 ser2.c -lm &&
./ser2 > /dev/null &&
python anim4.py

"""Portable entry point. Run with the Python interpreter from your environment."""
from __future__ import annotations
import argparse
import sys
from umi.study import main

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='smoke':
        profiles=[]
        for index,argument in enumerate(sys.argv[2:],start=2):
            if argument=='--profile':
                if index+1>=len(sys.argv):argparse.ArgumentParser().error('--profile requires a value')
                profiles.append(sys.argv[index+1])
            elif argument.startswith('--profile='):profiles.append(argument.split('=',1)[1])
        if any(value!='smoke' for value in profiles):
            argparse.ArgumentParser().error('smoke command requires --profile smoke; pilot/full are not allowed')
        sys.argv[1]='all'
        # Always append the tiny profile so abbreviated argparse options cannot
        # override the smoke command with a scientific training profile.
        sys.argv.extend(['--profile','smoke'])
    main()

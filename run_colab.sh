#!/usr/bin/env bash
# Full benchmark: lexical baseline plus three multilingual embedding models, with threshold sweeps.
set -e
for m in "" intfloat/multilingual-e5-small intfloat/multilingual-e5-base BAAI/bge-m3; do
  if [ -z "$m" ]; then python evaluate.py --sweep; python evaluate.py --threshold 0.30;
  else for a in 0.5 0.8; do python evaluate.py --model "$m" --alpha $a --sweep; done; fi
done

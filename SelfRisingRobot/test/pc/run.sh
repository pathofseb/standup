#!/bin/sh
# Build the PC check and the shared library used by RL/eval_c_policy.py.
set -e
cd "$(dirname "$0")"
mkdir -p build
gcc -std=c99 -O2 -Wall -Wextra -I../../lib/policy -o build/check_policy check_policy.c ../../lib/policy/policy.c -lm
gcc -std=c99 -O2 -Wall -Wextra -fPIC -shared -I../../lib/policy -o build/libpolicy.so ../../lib/policy/policy.c ../../lib/policy/imu_filter.c -lm
./build/check_policy
